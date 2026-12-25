"""CPU-only tests of the paired IQA reporting CLI."""

import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any


class ReportTest(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.rows: list[dict[str, Any]] = []
        for sid, baseline, change in [("b", 100, 1), ("a", 10, 1), ("c", 50, 0)]:
            for model, draws in [("original", [-1]), ("r15", [0, 1, 2]), ("r19", [0, 1, 2])]:
                for draw in draws:
                    value = baseline + {"original": 0, "r15": draw - 1, "r19": change}[model]
                    self.rows.append(
                        dict(
                            sample_id=sid,
                            model=model,
                            draw=draw,
                            scores=dict(
                                maniqa=value,
                                musiq=value,
                                niqe=value,
                                clipiqa=0.1,
                                topiq_nr=value,
                                brisque=value,
                                hyperiqa=value,
                                tres=value,
                            ),
                            calls=draw + 1,
                            status="ok",
                        )
                    )

    def run_report(self, *args: str) -> subprocess.CompletedProcess[str]:
        data = "".join(json.dumps(row) + "\n" for row in reversed(self.rows))
        (self.root / "scores.jsonl").write_text(data, encoding="utf-8")
        return subprocess.run(
            [sys.executable, str(Path(__file__).with_name("report.py")), str(self.root), *args],
            capture_output=True,
            text=True,
            timeout=15,
        )

    def test_paired_report(self) -> None:
        result = self.run_report("--images", "3")
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads((self.root / "report.json").read_text(encoding="utf-8"))
        self.assertEqual(report, json.loads(result.stdout))
        with (self.root / "per_image.csv").open(encoding="utf-8") as stream:
            table = list(csv.DictReader(stream))
        self.assertEqual([row["sample_id"] for row in table], ["a", "b", "c"])
        self.assertEqual(float(table[0]["maniqa_r15_mean"]), 10)
        self.assertAlmostEqual(float(table[0]["maniqa_r15_std"]), (2 / 3) ** 0.5)
        r19 = report["models"]["r19"]
        self.assertEqual(r19["calls_total"], 18)
        self.assertEqual(r19["calls_mean_per_draw"], 2)
        self.assertEqual(r19["metrics"]["niqe"]["degradation_rate"], 2 / 3)
        self.assertEqual(r19["metrics"]["maniqa"]["degradation_rate"], 0)
        self.assertEqual(r19["metrics"]["clipiqa"]["gain_vs_original"], 0)
        paired = report["r19_vs_r15"]
        groups = report["grouped_comparison"]
        self.assertEqual(list(groups["in_reward"]), ["maniqa", "niqe", "clipiqa", "topiq_nr"])
        self.assertEqual(list(groups["held_out"]), ["musiq", "brisque", "hyperiqa", "tres"])
        self.assertEqual(groups["held_out"]["brisque"]["direction"], "lower")
        self.assertEqual(paired["brisque"], paired["niqe"])
        self.assertEqual(r19["metrics"]["brisque"], r19["metrics"]["niqe"])
        for name in ("hyperiqa", "tres"):
            self.assertEqual(paired[name], paired["maniqa"])
        self.assertEqual(paired["maniqa"]["win_rate"], 2 / 3)
        self.assertEqual(paired["maniqa"]["ties"], 1)
        self.assertEqual(paired["maniqa"]["win_rate_ci95"], [0, 1])
        self.assertEqual(paired["niqe"]["win_rate"], 0)
        self.assertEqual(paired["niqe"]["mean_gain"], -2 / 3)
        self.assertEqual(paired["niqe"]["mean_gain_ci95"], [-1, 0])

    def test_single_jarvis_draw_against_r19_mean(self) -> None:
        self.rows = [row for row in self.rows if row["model"] != "r15" or row["draw"] == 1]
        for row in self.rows:
            if row["model"] == "r15":
                row.update(model="jarvisir", draw=0)
        result = self.run_report("--images", "3", "--baseline", "jarvisir")
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(report["models"]["jarvisir"]["draws_per_image"], 1)
        self.assertIsNone(report["models"]["jarvisir"]["metrics"]["maniqa"]["mean_within_image_std"])
        self.assertEqual(report["r19_vs_jarvisir"]["brisque"]["mean_gain"], -2 / 3)
        self.assertEqual(report["r19_vs_jarvisir"]["tres"]["mean_gain"], 2 / 3)
        self.rows.pop()
        self.assertIn("missing", self.run_report("--images", "3", "--baseline", "jarvisir").stderr)

    def test_invalid_inputs(self) -> None:
        self.assertIn("expected 200 images", self.run_report().stderr)
        row = self.rows.pop()
        self.assertIn("missing", self.run_report("--images", "3").stderr)
        self.rows.extend([row, row])
        self.assertIn("duplicate", self.run_report("--images", "3").stderr)
        self.rows.pop()
        for value in [float("nan"), float("inf"), True]:
            row["scores"]["niqe"] = value
            result = self.run_report("--images", "3")
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("invalid niqe", result.stderr)
        self.assertFalse((self.root / "report.json").exists())
        self.assertFalse((self.root / "per_image.csv").exists())


if __name__ == "__main__":
    unittest.main()
