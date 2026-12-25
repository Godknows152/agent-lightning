"""Require complete successful native outputs, then score both methods identically."""

import json
import subprocess
import sys
from pathlib import Path

from PIL import Image
from prepare import digest

SHARED = Path(__file__).resolve().parents[1] / "paired_iqa"
sys.path.insert(0, str(SHARED))
import score


def collect(root: Path) -> dict[score.Key, tuple[Path, int, str]]:
    samples = json.loads((root / "samples.json").read_text())
    archive = root.parent / "r15_vs_r19/full_b128/r19.jsonl"
    draws = {(r["sample_id"], r["draw"]): r for r in map(json.loads, archive.read_text().splitlines())}
    outputs = root / "outputs"
    jarvis = {}
    for path in sorted((outputs / "_logs").glob("manifest.tool_gpu*.jsonl")):
        for line in path.read_text().splitlines():
            row = json.loads(line)
            if row["status"] == "ok":
                jarvis[Path(row["input_path"]).stem] = row
    if len(samples) != 200 or set(jarvis) != set(samples):
        raise ValueError(f"Expected 200 successful JarvisIR outputs; missing: {sorted(samples.keys()-jarvis.keys())}")
    entries = {}
    for sid, sample in samples.items():
        original = Path(sample["original"])
        row = jarvis[sid]
        final = Path(row["output_path"])
        if not Path(row["input_path"]).samefile(original) or final != outputs / "fog" / f"{sid}.png":
            raise ValueError(f"JarvisIR path mismatch: {sid}")
        with Image.open(final) as image:
            if image.size != (512, 512):
                raise ValueError(f"Unexpected size: {final}")
            image.verify()
        if digest(original) != sample["hashes"][-1]:
            raise ValueError(f"Changed original: {sid}")
        entries["original", sid, -1] = original, 0, "ok"
        entries["jarvisir", sid, 0] = final, len(row["tools"]), "ok" if row["tools"] else "no_tool"
        for d, file in enumerate(sample["r19"]):
            r = draws[sid, d]
            if file != r["final"] or digest(Path(file)) != sample["hashes"][d]:
                raise ValueError(f"Changed R19 output: {sid}/{d}")
            entries["r19", sid, d] = Path(file), r["calls"], r["status"]
    return entries


def write_summary(root: Path) -> None:
    report = json.loads((root / "report.json").read_text())
    lines = [
        "# R19-90 与 JarvisIR 去雾配对复评",
        "",
        "200 张验证图，R19 每图三次取均值，JarvisIR 每图一次。原始分数按箭头判优；"
        "增益已统一方向，正值有利于 R19。95% 区间按图配对重采样 10000 次。",
        "",
        "验证集参与了 R19 检查点选择，不是独立测试集，也不是等推理成本对照。",
        "",
    ]
    for key, title in [("in_reward", "参与 R19 训练奖励"), ("held_out", "未参与 R19 训练奖励")]:
        lines.extend(
            [
                f"## {title}",
                "",
                "| 指标 | 原图 | JarvisIR | R19 | R19 增益 | 95% CI | 胜/平/负 |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for name, row in report["grouped_comparison"][key].items():
            arrow = "↓" if row["direction"] == "lower" else "↑"
            low, high = row["mean_gain_ci95"]
            stats = report["r19_vs_jarvisir"][name]
            lines.append(
                f"| {name} {arrow} | {row['original']:.5f} | {row['jarvisir']:.5f} | {row['r19']:.5f} "
                f"| {row['mean_gain']:+.5f} | [{low:+.5f}, {high:+.5f}] "
                f"| {stats['wins']}/{stats['ties']}/{stats['losses']} |"
            )
        lines.append("")
    (root / "summary.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    root = Path(sys.argv[1])
    score.score_entries(root, "cuda:0", collect(root))
    subprocess.run([sys.executable, str(SHARED / "report.py"), str(root), "--baseline", "jarvisir"], check=True)
    write_summary(root)
