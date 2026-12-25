"""Export the fixed fog actor checkpoints on CPU: python export.py ROOT {r15,r19}."""

import argparse
import filecmp
import os
import shutil
import tempfile
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch.distributed.tensor import Shard

STEPS = {"r15": 140, "r19": 90}
RUNS = (
    Path(__file__).resolve().parents[3]
    / "examples/image_restoration_multi_agent/old_verl_grpo"
    / "outputs/fog/v4.1.4/2gpu"
)
BASE = Path("/home/LXJ/Python_Projects/Models/Qwen3.5-9B")
FILES = (
    "config.json",
    "chat_template.jinja",
    "tokenizer.json",
    "tokenizer_config.json",
    "preprocessor_config.json",
    "video_preprocessor_config.json",
    "merges.txt",
    "vocab.json",
)
MODEL = "model.safetensors"


def merge(source: Path) -> dict[str, torch.Tensor]:
    left, right = [
        torch.load(source / f"model_world_size_2_rank_{rank}.pt", map_location="cpu", weights_only=False, mmap=True)
        for rank in range(2)
    ]
    if len(left) != 760 or left.keys() != right.keys():
        raise ValueError(f"Unexpected FSDP state dict: {source}")
    weights = {}
    for key, x in left.items():
        y = right[key]
        if x.placements != (Shard(0),) or y.placements != x.placements or x.dtype != y.dtype:
            raise ValueError(f"Incompatible shards: {key}")
        value = torch.cat((x.to_local(), y.to_local()), dim=0)
        if value.shape != x.shape or value.shape != y.shape:
            raise ValueError(f"Shape mismatch: {key}")
        weights[key] = value
    return weights


def verify(folder: Path, source: Path, weights: dict[str, torch.Tensor]) -> None:
    if folder.is_symlink() or {p.name for p in folder.iterdir()} != {*FILES, MODEL}:
        raise ValueError(f"Unexpected export directory: {folder}")
    for name in FILES:
        if not filecmp.cmp(BASE / name, folder / name, shallow=False):
            raise ValueError(f"Configuration mismatch: {folder / name}")
    with safe_open(folder / MODEL, framework="pt", device="cpu") as saved:
        if (saved.metadata() or {}).get("source") != str(source) or set(saved.keys()) != weights.keys():
            raise ValueError(f"Wrong checkpoint or incomplete weights: {folder}")
        for key, expected in weights.items():
            actual = saved.get_tensor(key)
            if actual.dtype != expected.dtype or not torch.equal(actual, expected):
                raise ValueError(f"Weight mismatch: {folder} {key}")


def export(root: Path, run: str) -> None:
    source = (RUNS / f"1214_branch_entropy_9b_2gpu_{run}/global_step_{STEPS[run]}/actor").resolve(strict=True)
    root.mkdir(parents=True, exist_ok=True)
    dest = root / f"hf{run[1:]}"
    torch.set_num_threads(6)
    weights = merge(source)
    if dest.exists():
        verify(dest, source, weights)
    else:
        # Publish only after a complete read-back; never mix new files into an old export.
        with tempfile.TemporaryDirectory(dir=root, prefix=f".{dest.name}-") as tmp:
            staging = Path(tmp)
            for name in FILES:
                shutil.copyfile(BASE / name, staging / name)
            save_file(weights, staging / MODEL, metadata={"format": "pt", "source": str(source)})
            verify(staging, source, weights)
            staging.rename(dest)
    print(f"Verified {len(weights)} tensors: {source} -> {dest}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("run", choices=STEPS)
    args = parser.parse_args()
    export(args.root, args.run)
