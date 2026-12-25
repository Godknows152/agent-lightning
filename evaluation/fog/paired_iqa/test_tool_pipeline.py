"""CPU-only queue and BCHW contract tests. No training or GPU imports needed by the dispatcher."""

import asyncio
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from candidate_worker import infer
from PIL import Image
from tool_pipeline import ToolPipeline


class _Tool:
    candidate_tool_runtimes = {
        "fog": {"model": "focal_dehaze"},
        "other": {"model": "unknown"},
    }

    def __init__(self):
        self.native = []
        self.runtime_pool = self

    async def run(self, fn, **kwargs):
        return fn(None)

    async def _run_action_and_score(
        self, action, current_image, output_dir, instance_id
    ):
        self.native.append((action, instance_id))
        return instance_id

    async def _aget_iqa_scores(self, image_path):
        if image_path == "bad":
            raise RuntimeError("IQA failed")
        return [image_path]


class _Pipeline(ToolPipeline):
    def _restore(self, worker, calls):
        self.groups.append([c.instance for c in calls])
        return [{"output_path": c.instance} for c in calls]


class PipelineTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tool = _Tool()
        self.paths = []
        for i, size in enumerate([(4, 5), (5, 4), (4, 5)]):
            path = Path(tmp.name) / f"{i}.png"
            Image.new("RGB", size).save(path)
            self.paths.append(str(path))

    async def test_compatible_calls_only_and_ordered_results(self):
        async with _Pipeline(
            self.tool, capacity=6, batch_size=2, wait_ms=15
        ) as pipeline:
            pipeline.groups = []
            results = await asyncio.gather(
                *(
                    self.tool._run_action_and_score("fog", path, "", str(i))
                    for i, path in enumerate(self.paths)
                ),
                self.tool._run_action_and_score("other", "", "", "3"),
                self.tool._run_action_and_score("native", "", "", "4"),
                self.tool._aget_iqa_scores("5"),
            )
        self.assertEqual(pipeline.groups, [["0", "2"], ["1"]])
        self.assertEqual([scores for _, scores in results[:3]], [["0"], ["1"], ["2"]])
        self.assertEqual(results[3:], ["3", "4", ["5"]])
        self.assertEqual(self.tool._run_action_and_score.__self__, self.tool)
        self.assertEqual(pipeline.stats["max_batch"], 2)

    async def test_batch_size_one_is_native(self):
        async with ToolPipeline(self.tool, capacity=1, batch_size=1):
            self.assertEqual(
                await self.tool._run_action_and_score("fog", "", "", "single"), "single"
            )

    async def test_errors_are_not_swallowed_or_misrouted(self):
        async with _Pipeline(self.tool, capacity=2, batch_size=2) as pipeline:
            pipeline.groups = []
            results = await asyncio.gather(
                *(
                    self.tool._run_action_and_score("fog", self.paths[0], "", i)
                    for i in ("bad", "good")
                ),
                return_exceptions=True,
            )
            self.assertIsInstance(results[0], RuntimeError)
            self.assertEqual(results[1][1], ["good"])
            pipeline._restore = lambda worker, calls: []
            errors = await asyncio.gather(
                *(
                    self.tool._run_action_and_score("fog", self.paths[0], "", i)
                    for i in ("a", "b")
                ),
                return_exceptions=True,
            )
            self.assertTrue(all(isinstance(e, RuntimeError) for e in errors))

    async def test_cancellation_waits_for_active_scratch_and_removes_queued_work(self):
        started, finish = asyncio.Event(), asyncio.Event()

        async def block(action, image, directory, instance):
            started.set()
            await finish.wait()
            self.tool.native.append(instance)

        self.tool._run_action_and_score = block
        async with ToolPipeline(self.tool, capacity=2) as pipeline:
            tasks = [
                asyncio.create_task(
                    self.tool._run_action_and_score("native", "", "", i)
                )
                for i in range(4)
            ]
            await asyncio.wait_for(started.wait(), 1)
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks[1:], return_exceptions=True)
            self.assertFalse(tasks[0].done())
            finish.set()
            with self.assertRaises(asyncio.CancelledError):
                await tasks[0]
            self.assertEqual(self.tool.native, [0])
            self.assertLessEqual(pipeline.stats["queue_peak"], 2)

    async def test_lazy_check(self):
        del self.tool.runtime_pool
        async with ToolPipeline(self.tool, capacity=1):
            pass


class WorkerTests(unittest.TestCase):
    def test_bchw_pad_crop_and_split(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch unavailable")
        for name, multiple in (
            ("nafnet_denoise", 1),
            ("focal_dehaze", 4),
            ("focal_desnow", 4),
            ("mb_taylorformer_dehaze", 8),
        ):
            saved = {}

            def pad(images, m):
                self.assertEqual(m, multiple)
                return torch.nn.functional.pad(images, (0, -6 % m, 0, -5 % m)), 5, 6

            def forward(images):
                self.assertEqual(
                    tuple(images.shape), (2, 3, 5 + -5 % multiple, 6 + -6 % multiple)
                )
                return [None, None, images] if name.startswith("focal_") else images

            api = SimpleNamespace(
                torch=torch,
                _pad_to_multiple=pad,
                _load_image=lambda path, device: torch.full(
                    (1, 3, 5, 6), int(path.name)
                ),
                _save_image=lambda tensor, path: saved.update({path.name: tensor}),
            )
            infer(api, name, forward, ["1", "2"], ["A", "B"], "cpu")
            for i, path in enumerate(("A", "B"), 1):
                self.assertTrue(torch.equal(saved[path], torch.full((1, 3, 5, 6), i)))


if __name__ == "__main__":
    unittest.main()
