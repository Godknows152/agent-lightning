"""Score paired restoration images with raw pyiqa metrics (verl environment)."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Callable

from paired_metrics import METRICS
Row = dict[str, Any]
Key = tuple[str, str, int]


def build_scorer(device: str) -> Callable[[Path], dict[str, float]]:
    import pyiqa
    import torch

    torch.manual_seed(42)
    print(f"pyiqa={pyiqa.__file__} device={device}", flush=True)
    models = {name: pyiqa.create_metric(name, device=device).eval() for name in METRICS}

    @torch.inference_mode()
    def score(path: Path) -> dict[str, float]:
        # Raw scores: specifically do not negate NIQE as the training reward does.
        torch.manual_seed(42)
        return {name: float(model(str(path)).item()) for name, model in models.items()}

    return score


def manifest(root: Path) -> dict[Key, tuple[Path, int, str]]:
    entries: dict[Key, tuple[Path, int, str]] = {}
    for model in ("r15", "r19"):
        with (root / f"{model}.jsonl").open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                sid, draw, calls, status = (row[k] for k in ("sample_id", "draw", "calls", "status"))
                key = model, sid, draw
                if not isinstance(sid, str) or not sid or type(draw) is not int or draw not in range(3):
                    raise ValueError(f"Invalid sample or draw: {key}")
                if type(calls) is not int or calls < 0 or not isinstance(status, str) or not status:
                    raise ValueError(f"Invalid calls or status: {key}")
                original, final = Path(row["original"]), Path(row["final"])
                for path in (original, final):
                    if not path.is_absolute() or not path.is_file():
                        raise ValueError(f"Expected absolute image path: {key} {path}")
                if key in entries:
                    raise ValueError(f"Duplicate: {key}")
                if entries.setdefault(("original", sid, -1), (original, 0, "ok"))[0] != original:
                    raise ValueError(f"Conflicting originals for {sid}")
                entries[key] = final, calls, status
    if not entries or any(("r19" if m == "r15" else "r15", s, d) not in entries for m, s, d in entries if d >= 0):
        raise ValueError("Expected nonempty paired manifests")
    return entries


def validate(scores: dict[str, float]) -> None:
    if set(scores) != set(METRICS) or not all(type(v) in (float, int) and math.isfinite(v) for v in scores.values()):
        raise ValueError(f"Invalid raw IQA scores: {scores}")


def run(root: Path, device: str) -> None:
    score_entries(root, device, manifest(root))


def score_entries(root: Path, device: str, entries: dict[Key, tuple[Path, int, str]]) -> None:
    output = root / "scores.jsonl"
    # Bind each saved row to the input bytes, even if a rerun replaces a PNG in place.
    hashes = {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in {p for p, _, _ in entries.values()}}
    cache: dict[str, dict[str, float]] = {}
    done: set[Key] = set()
    scorer = None
    with output.open("a+b") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        stream.seek(0)
        for line in stream:
            if not line.endswith(b"\n"):
                # A process killed during append can leave an incomplete last record.
                stream.truncate(stream.tell() - len(line))
                break
            row: Row = json.loads(line)
            if "fast_score" in row:
                raise ValueError("Different scoring protocol: resume with fast_score.py")
            key = row["model"], row["sample_id"], row["draw"]
            if key in done or key not in entries:
                raise ValueError(f"Duplicate or unknown saved result: {key}")
            path, calls, status = entries[key]
            if (row["calls"], row["status"], row["sha256"]) != (calls, status, hashes[path]):
                raise ValueError(f"Input changed for saved result: {key}")
            validate(row["scores"])
            cache[hashes[path]] = row["scores"]
            done.add(key)
        print(f"Resuming {len(done)}/{len(entries)}", flush=True)
        for key, (path, calls, status) in entries.items():
            if key in done:
                continue
            digest = hashes[path]
            if digest not in cache:
                if scorer is None:
                    scorer = build_scorer(device)
                cache[digest] = scorer(path)
                validate(cache[digest])
            model, sid, draw = key
            result = dict(
                model=model, sample_id=sid, draw=draw, scores=cache[digest], calls=calls, status=status, sha256=digest
            )
            stream.write((json.dumps(result, allow_nan=False) + "\n").encode())
            stream.flush()
            done.add(key)
            if len(done) % 20 == 0 or len(done) == len(entries):
                print(f"Scored {len(done)}/{len(entries)}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    run(args.root, args.device)
