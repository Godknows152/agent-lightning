"""Run with python test_score.py (no torch or GPU needed)."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import score


class ScoreTest(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.output = self.root / "scores.jsonl"
        original = self.root / "input.png"
        original.write_bytes(b"original")
        for name in ("r15", "r19"):
            image = self.root / f"{name}.png"
            image.write_bytes(name.encode())
            with (self.root / f"{name}.jsonl").open("w") as stream:
                for draw in range(3):
                    row = dict(
                        sample_id="a", draw=draw, original=str(original), final=str(image), calls=draw, status="ok"
                    )
                    print(json.dumps(row), file=stream)

    def test_resume_and_deduplication(self) -> None:
        scores = dict.fromkeys(score.METRICS, 3.7)
        with patch.object(score, "build_scorer") as build:
            build.return_value.side_effect = [scores, RuntimeError("interrupted"), scores, scores]
            with self.assertRaises(RuntimeError):
                score.run(self.root, "cpu")
            with self.output.open("ab") as out:
                out.write(b'{"truncated":')
            score.run(self.root, "cpu")
            score.run(self.root, "cpu")
            self.assertEqual(build.return_value.call_count, 4)
            self.assertEqual(build.call_count, 2)
        rows = [json.loads(line) for line in self.output.read_text().splitlines()]
        self.assertEqual(len(rows), 7)
        self.assertEqual([r["draw"] for r in rows if r["model"] == "original"], [-1])
        self.assertEqual([r["calls"] for r in rows], [0, 0, 1, 2, 0, 1, 2])
        self.assertTrue(all(r["scores"] == scores for r in rows))
        (self.root / "r19.png").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "Input changed"):
            score.run(self.root, "cpu")

    def test_invalid_pairs(self) -> None:
        path = self.root / "r19.jsonl"
        path.write_text(path.read_text() * 2)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            score.manifest(self.root)
        path.write_text("")
        with self.assertRaisesRegex(ValueError, "paired"):
            score.manifest(self.root)

    def test_invalid_metrics(self) -> None:
        for scores in ({"niqe": 1.2}, dict.fromkeys(score.METRICS, float("nan"))):
            with self.assertRaises(ValueError):
                score.validate(scores)


if __name__ == "__main__":
    unittest.main()
