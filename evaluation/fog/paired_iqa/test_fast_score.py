"""CPU tests: run with the verl Python; no checkpoints required."""

from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

import fast_score
import score


class FastScoreTest(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.output = self.root / "scores.jsonl"
        for index, width in enumerate((20, 21, 20, 20, 21)):
            Image.new("RGB", (width, 18), (index, 0, 0)).save(self.root / f"{index}.png")
        (self.root / "alias.png").write_bytes((self.root / "1.png").read_bytes())
        for name, images in (("r15", (1, 2, 3)), ("r19", ("alias", 4, 0))):
            with (self.root / f"{name}.jsonl").open("w") as stream:
                for draw, index in enumerate(images):
                    row = dict(
                        sample_id="a",
                        draw=draw,
                        calls=draw,
                        status="ok",
                        original=str(self.root / "0.png"),
                        final=str(self.root / f"{index}.png"),
                    )
                    print(json.dumps(row), file=stream)

    @staticmethod
    def scores(path: Path) -> fast_score.Scores:
        with Image.open(path) as image:
            return dict.fromkeys(score.METRICS, float(image.getpixel((0, 0))[0]))

    def test_resume(self) -> None:
        def batch(paths: list[Path]) -> list[fast_score.Scores]:
            return [self.scores(path) for path in paths]

        with patch.object(fast_score, "Scorer") as create:
            scorer = create.return_value
            scorer.batch.side_effect = [batch([self.root / "0.png", self.root / "2.png"]), RuntimeError("stop")]
            with self.assertRaisesRegex(RuntimeError, "stop"):
                fast_score.run(self.root, "cpu", 2)
            with self.output.open("ab") as stream:
                stream.write(b'{"truncated":')
            scorer.batch.side_effect = batch
            fast_score.run(self.root, "cpu", 2)
            fast_score.run(self.root, "cpu", 2)
            self.assertEqual(create.call_count, 2)
            self.assertEqual(
                [[p.stem for p in c.args[0]] for c in scorer.batch.call_args_list],
                [["0", "2"], ["3"], ["1", "4"], ["3"]],
            )
            scorer.reference.side_effect = self.scores
            fast_score.run(self.root, "cpu", 2, verify=True)
            self.assertEqual(scorer.reference.call_count, 5)
            self.assertEqual(scorer.batch.call_count, 4)
        expected = score.manifest(self.root)
        for line in self.output.read_text().splitlines():
            row = json.loads(line)
            path, calls, status = expected.pop((row["model"], row["sample_id"], row["draw"]))
            self.assertEqual((row["calls"], row["status"], row["scores"]), (calls, status, self.scores(path)))
        self.assertFalse(expected)
        with self.assertRaisesRegex(ValueError, "protocol"):
            score.run(self.root, "cpu")
        with self.assertRaisesRegex(ValueError, "protocol"):
            fast_score.run(self.root, "cpu", 3)
        (self.root / "alias.png").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "Input changed"):
            fast_score.run(self.root, "cpu", 2)

    def test_reject_bad_batches_before_append(self) -> None:
        row = self.scores(self.root / "0.png")
        with patch.object(fast_score, "Scorer") as create:
            scorer = create.return_value
            scorer.reference.side_effect = self.scores
            for rows in ([row], [row, {**row, "niqe": float("nan")}], [row, row]):
                scorer.batch.return_value = rows
                with self.assertRaises(ValueError):
                    fast_score.run(self.root, "cpu", 2, verify=True)
                self.assertEqual(self.output.read_bytes(), b"")

    @unittest.skipUnless(importlib.util.find_spec("pyiqa"), "requires the verl pyiqa environment")
    def test_tensor_batch(self) -> None:
        import torch
        from pyiqa.utils.img_util import imread2tensor

        def metric(x: torch.Tensor | str) -> torch.Tensor:
            if isinstance(x, str):
                x = imread2tensor(x, rgb=True)[None]
            return x[:, 0, 0, 0]

        def random_metric(x: torch.Tensor | str) -> torch.Tensor:
            return metric(x) + torch.rand(1)

        scorer = fast_score.Scorer.__new__(fast_score.Scorer)
        scorer.device = "cpu"
        scorer.models = dict.fromkeys(score.METRICS, metric)
        scorer.models["maniqa"] = random_metric
        paths = [self.root / "2.png", self.root / "3.png"]
        self.assertEqual(scorer.batch(paths), [scorer.reference(path) for path in paths])
        scorer.models["niqe"] = lambda x: torch.tensor(1.0)
        with self.assertRaisesRegex(ValueError, "niqe"):
            scorer.batch(paths)


if __name__ == "__main__":
    unittest.main()
