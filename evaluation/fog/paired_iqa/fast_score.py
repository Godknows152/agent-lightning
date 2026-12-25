"""Batch raw paired IQA on equal-sized images; use --verify to check against path inference."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
from pathlib import Path
from typing import Any, BinaryIO

import score

Scores = dict[str, float]
BATCHED = ("musiq", "niqe", "clipiqa", "topiq_nr")
PER_IMAGE = tuple(name for name in score.METRICS if name not in BATCHED)
SEED = 42


class Scorer:
    def __init__(self, device: str):
        import pyiqa
        import torch

        torch.manual_seed(SEED)
        print(f"pyiqa={pyiqa.__file__} device={device}", flush=True)
        self.device = device
        self.models = {name: pyiqa.create_metric(name, device=device).eval() for name in score.METRICS}

    def batch(self, paths: list[Path]) -> list[Scores]:
        import torch
        from pyiqa.utils.img_util import imread2tensor

        with torch.inference_mode():
            # Match pyiqa's path loader. Never pad, resize or change precision for batching.
            images = torch.stack([imread2tensor(str(path), rgb=True) for path in paths]).to(self.device)
            rows: list[Scores] = []
            for image in images.split(1):
                # Keep crop sampling independent of batch position and resume point.
                torch.manual_seed(SEED)
                rows.append({name: float(self.models[name](image).item()) for name in PER_IMAGE})
            for name in BATCHED:
                values = self.models[name](images)
                if values.numel() != len(rows) or (values.ndim and values.shape[0] != len(rows)):
                    raise ValueError(f"{name}: expected {len(rows)} scalar scores, got {values.shape}")
                for row, value in zip(rows, values.reshape(-1).tolist(), strict=True):
                    row[name] = float(value)
            return rows

    def reference(self, path: Path) -> Scores:
        import torch

        # Same path calls and order as score.build_scorer, without loading a second set of weights.
        with torch.inference_mode():
            torch.manual_seed(SEED)
            return {name: float(model(str(path)).item()) for name, model in self.models.items()}


def resume(
    stream: BinaryIO, entries: dict[score.Key, tuple[Path, int, str]], hashes: dict[Path, str], protocol: dict[str, Any]
) -> tuple[set[score.Key], dict[str, Scores]]:
    done: set[score.Key] = set()
    cache: dict[str, Scores] = {}
    stream.seek(0)
    for line in stream:
        if not line.endswith(b"\n"):
            stream.truncate(stream.tell() - len(line))
            break
        row = json.loads(line)
        key = row["model"], row["sample_id"], row["draw"]
        if row.get("fast_score") != protocol:
            raise ValueError(f"Different scoring protocol: {key}")
        if type(key[2]) is not int or key in done or key not in entries:
            raise ValueError(f"Duplicate or unknown saved result: {key}")
        path, calls, status = entries[key]
        digest = hashes[path]
        if type(row["calls"]) is not int or (row["calls"], row["status"], row["sha256"]) != (calls, status, digest):
            raise ValueError(f"Input changed for saved result: {key}")
        score.validate(row["scores"])
        if cache.setdefault(digest, row["scores"]) != row["scores"]:
            raise ValueError(f"Conflicting scores for {digest}")
        done.add(key)
    return done, cache


def run(root: Path, device: str, batch_size: int = 4, verify: bool = False) -> None:
    from PIL import Image

    if batch_size < 1:
        raise ValueError("--batch-size must be positive")
    entries = score.manifest(root)
    protocol = dict(version=2, batch_size=batch_size, device=device, seed=SEED)
    hashes: dict[Path, str] = {}
    unique: dict[str, Path] = {}
    keys: dict[str, list[score.Key]] = {}
    for key, (path, _, _) in entries.items():
        if path not in hashes:
            hashes[path] = hashlib.sha256(path.read_bytes()).hexdigest()
        digest = hashes[path]
        unique.setdefault(digest, path)
        keys.setdefault(digest, []).append(key)

    with (root / "scores.jsonl").open("a+b") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        done, cache = resume(stream, entries, hashes, protocol)
        print(f"Resuming {len(done)}/{len(entries)}, {len(unique)} unique images, {protocol}", flush=True)
        groups: dict[tuple[int, int], list[str]] = {}
        for digest, path in unique.items():
            if digest not in cache or verify:
                with Image.open(path) as image:
                    groups.setdefault(image.size, []).append(digest)
            else:
                groups.setdefault((0, 0), []).append(digest)  # Cached aliases need no image decoding.

        scorer = Scorer(device) if verify or len(cache) < len(unique) else None
        max_error = dict.fromkeys(score.METRICS, 0.0)
        for group in groups.values():
            for start in range(0, len(group), batch_size):
                batch = group[start : start + batch_size]
                missing = [digest for digest in batch if digest not in cache]
                if missing:
                    assert scorer is not None
                    rows = scorer.batch([unique[d] for d in missing])
                    for digest, scores in zip(missing, rows, strict=True):
                        score.validate(scores)
                        cache[digest] = scores
                if verify:
                    assert scorer is not None
                    for digest in batch:
                        reference = scorer.reference(unique[digest])
                        score.validate(reference)
                        for name, value in reference.items():
                            error = abs(cache[digest][name] - value)
                            max_error[name] = max(max_error[name], error)
                            if error > 1e-5 + 1e-5 * abs(value):
                                raise ValueError(f"{unique[digest]} {name}: batch={cache[digest][name]} ref={value}")
                for digest in batch:
                    for key in keys[digest]:
                        if key in done:
                            continue
                        model, sid, draw = key
                        _, calls, status = entries[key]
                        result = dict(
                            model=model,
                            sample_id=sid,
                            draw=draw,
                            scores=cache[digest],
                            calls=calls,
                            status=status,
                            sha256=digest,
                            fast_score=protocol,
                        )
                        stream.write((json.dumps(result, allow_nan=False) + "\n").encode())
                        stream.flush()
                        done.add(key)
                        if len(done) % 20 == 0 or len(done) == len(entries):
                            print(f"Scored {len(done)}/{len(entries)}", flush=True)
        if verify:
            print(f"Verified {len(unique)} unique images, max_abs_error={max_error}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--verify", action="store_true", help="Compare every unique image with serial path inference")
    args = parser.parse_args()
    run(args.root, args.device, args.batch_size, args.verify)
