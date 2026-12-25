"""Freeze the exact R19 inputs and verify all archived image hashes before inference."""

import hashlib
import json
import re
import sys
from pathlib import Path


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(root: Path) -> None:
    src = root.parent / "r15_vs_r19/full_b128"
    inputs = root / "inputs/fog"
    inputs.mkdir(parents=True, exist_ok=True)
    hashes = {
        (r["sample_id"], r["model"], r["draw"]): r["sha256"]
        for r in map(json.loads, (src / "scores.jsonl").read_text().splitlines())
    }
    samples = {}
    for r in map(json.loads, (src / "r19.jsonl").read_text().splitlines()):
        sid, draw = r["sample_id"], r["draw"]
        if not re.fullmatch(r"fog-\d+", sid) or r["model"] != "r19" or draw not in range(3):
            raise ValueError(sid)
        entry = samples.setdefault(sid, {"original": r["original"], "r19": [None] * 3})
        if entry["original"] != r["original"] or entry["r19"][draw] is not None:
            raise ValueError(f"Conflicting sample {sid}")
        entry["r19"][draw] = r["final"]
    if len(samples) != 200:
        raise ValueError("Expected 200 R19 inputs")
    for sid, entry in samples.items():
        paths = [*entry["r19"], entry["original"]]
        entry["hashes"] = [digest(Path(p)) for p in paths]
        expected = [hashes[sid, "r19", d] for d in range(3)] + [hashes[sid, "original", -1]]
        if entry["hashes"] != expected:
            raise ValueError(f"Archive changed: {sid}")
        link = inputs / f"{sid}.png"
        if not link.exists():
            link.symlink_to(entry["original"])
        if not link.samefile(entry["original"]):
            raise ValueError(link)
    if set(inputs.iterdir()) != {inputs / f"{sid}.png" for sid in samples}:
        raise ValueError("Unexpected input files")
    manifest = root / "samples.json"
    if manifest.exists() and json.loads(manifest.read_text()) != samples:
        raise ValueError("Cannot resume with different samples")
    manifest.write_text(json.dumps(samples, sort_keys=True, indent=2, ensure_ascii=False))
    print("Verified 200 originals, 600 R19 draws", flush=True)


if __name__ == "__main__":
    prepare(Path(sys.argv[1]))
