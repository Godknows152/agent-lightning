"""Summarize complete paired fog IQA runs, using images rather than draws as replicates."""

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from paired_metrics import LOWER_IS_BETTER, METRIC_GROUPS, METRICS

DRAWS = {"original": (-1,), "r15": (0, 1, 2), "r19": (0, 1, 2)}
SEED = 42
RESAMPLES = 10_000
Record = dict[str, Any]


def load_scores(
    path: Path, images: int, draws_by_model: dict[str, tuple[int, ...]] = DRAWS
) -> dict[str, dict[tuple[str, int], Record]]:
    """Require one original and both complete draw sets for every sample ID."""
    if images < 1:
        raise ValueError("--images must be positive")
    grouped: dict[str, dict[tuple[str, int], Record]] = {}
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            try:
                row = json.loads(line)
                sid, model, draw = row["sample_id"], row["model"], row["draw"]
                if not isinstance(sid, str) or not sid.strip():
                    raise ValueError("invalid sample_id")
                if model not in draws_by_model or type(draw) is not int or draw not in draws_by_model[model]:
                    raise ValueError(f"invalid model/draw: {model}/{draw}")
                if type(row["calls"]) is not int or row["calls"] < 0:
                    raise ValueError("invalid calls")
                if not isinstance(row["status"], str) or not row["status"].strip():
                    raise ValueError("invalid status")
                for metric in METRICS:
                    value = row["scores"][metric]
                    if type(value) not in (int, float) or not math.isfinite(value):
                        raise ValueError(f"invalid {metric}")
                sample = grouped.setdefault(sid, {})
                if (model, draw) in sample:
                    raise ValueError(f"duplicate {sid}/{model}/{draw}")
                sample[model, draw] = row
            except (ValueError, KeyError, TypeError, OverflowError) as exc:
                raise ValueError(f"{path}:{number}: {exc}") from exc
    if len(grouped) != images:
        raise ValueError(f"expected {images} images, got {len(grouped)}")
    expected = {(model, draw) for model, draws in draws_by_model.items() for draw in draws}
    for sid, sample in grouped.items():
        missing = expected.difference(sample)
        if missing:
            raise ValueError(f"{sid}: missing {sorted(missing)}")
    return grouped


def summarize(root: Path, images: int, baseline: str = "r15") -> tuple[Record, list[Record]]:
    """Return model statistics and a wide table with one row per source image."""
    if baseline not in ("r15", "jarvisir"):
        raise ValueError(baseline)
    draws_by_model = DRAWS if baseline == "r15" else {"original": (-1,), "jarvisir": (0,), "r19": (0, 1, 2)}
    grouped = load_scores(root / "scores.jsonl", images, draws_by_model)
    table: list[Record] = [{"sample_id": sid} for sid in sorted(grouped)]
    models: dict[str, Record] = {}
    paired: dict[str, Record] = {}
    report = {
        "images": images,
        "metric_groups": METRIC_GROUPS,
        "lower_is_better": sorted(LOWER_IS_BETTER),
        "models": models,
        f"r19_vs_{baseline}": paired,
        "bootstrap": {"unit": "image", "method": "percentile", "resamples": RESAMPLES, "seed": SEED},
        "conventions": {
            "gain": "positive is better; reverse sign for lower_is_better metrics",
            "degradation_rate": "fraction of image means strictly worse than original",
            "win_rate": "strict wins / all images, ties included in denominator",
            "within_image_std_ddof": 0,
        },
    }
    records = {}
    for model, draws in draws_by_model.items():
        rows = [[grouped[item["sample_id"]][model, d] for d in draws] for item in table]
        records[model] = rows
        calls = np.array([[r["calls"] for r in sample] for sample in rows])
        models[model] = {
            "draws_per_image": len(draws),
            "status_counts": dict(Counter(r["status"] for sample in rows for r in sample)),
            "calls_total": int(calls.sum()),
            "calls_mean_per_draw": float(calls.mean()),
            "metrics": {},
        }
        for item, count in zip(table, calls.mean(axis=1)):
            item[f"{model}_calls_mean"] = float(count)

    # Reuse the same image indices across metrics; never resample individual draws.
    indices = np.random.default_rng(SEED).integers(images, size=(RESAMPLES, images))

    def ci95(values: np.ndarray) -> list[float]:
        return np.percentile(values[indices].mean(axis=1), [2.5, 97.5]).tolist()

    for metric in METRICS:
        sign = -1 if metric in LOWER_IS_BETTER else 1
        means = {}
        for model, rows in records.items():
            scores = np.array([[r["scores"][metric] for r in sample] for sample in rows], dtype=float)
            # Identical copies (e.g. 0.1 three times) must tie the original exactly.
            centered = scores - scores[:, :1]
            means[model] = scores[:, 0] + centered.mean(axis=1)
            std = centered.std(axis=1)
            gain = sign * (means[model] - means["original"])
            stats = {"mean": float(means[model].mean())}
            if model != "original":
                stats.update(
                    mean_within_image_std=float(std.mean()) if len(draws_by_model[model]) > 1 else None,
                    gain_vs_original=float(gain.mean()),
                    degradation_rate=float((gain < 0).mean()),
                )
            models[model]["metrics"][metric] = stats
            for i, item in enumerate(table):
                item[f"{metric}_{model}_mean"] = float(means[model][i])
                if model != "original":
                    item[f"{metric}_{model}_std"] = float(std[i]) if len(draws_by_model[model]) > 1 else None
                    item[f"{metric}_{model}_gain_vs_original"] = float(gain[i])

        gain = sign * (means["r19"] - means[baseline])
        wins = gain > 0
        paired[metric] = {
            "mean_gain": float(gain.mean()),
            "mean_gain_ci95": ci95(gain),
            "wins": int(wins.sum()),
            "ties": int((gain == 0).sum()),
            "losses": int((gain < 0).sum()),
            "win_rate": float(wins.mean()),
            "win_rate_ci95": ci95(wins),
        }
        for item, delta in zip(table, gain):
            item[f"{metric}_r19_vs_{baseline}_gain"] = float(delta)
    # Keep existing flat lookup keys for downstream readers; group the comparison for humans.
    report["grouped_comparison"] = {
        group: {
            name: {
                "direction": "lower" if name in LOWER_IS_BETTER else "higher",
                **{model: stats["metrics"][name]["mean"] for model, stats in models.items()},
                "mean_gain": paired[name]["mean_gain"],
                "mean_gain_ci95": paired[name]["mean_gain_ci95"],
            }
            for name in names
        }
        for group, names in METRIC_GROUPS.items()
    }
    return report, table


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--images", type=int, default=200)
    parser.add_argument("--baseline", choices=("r15", "jarvisir"), default="r15")
    args = parser.parse_args()
    try:
        report, table = summarize(args.root, args.images, args.baseline)
        text = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    with (args.root / "per_image.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    (args.root / "report.json").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
