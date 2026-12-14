"""Standalone CPU checks; do not import Ray, CUDA or the training package."""

import asyncio
import runpy
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

LPTScheduler = runpy.run_path(str(Path(__file__).parents[1] / "verl/tools/restoration_lpt.py"))["LPTScheduler"]


def _loaded(device, model):
    return device == "b" and model == "hot"


class TestLPT(unittest.TestCase):
    def pool(self, devices="a"):
        executor = ThreadPoolExecutor(len(devices))
        self.addCleanup(executor.shutdown)
        return LPTScheduler([SimpleNamespace(device=d) for d in devices], executor, lambda w, fn: fn(w))

    def test_batch_and_reuse(self):
        pool = self.pool()
        order = []

        async def batch(items):
            def submit(action, pixels, model):
                return pool.run(lambda w: order.append(action) or action, action, pixels, model, _loaded)

            return await asyncio.gather(*(submit(*item) for item in items))

        items = [("small", 100, None), ("large", 1_000_000, None), ("cold", 100, "cold")]
        with patch.dict(pool._execute.__globals__, perf_counter=iter([0, 1, 2, 3, 4, 14]).__next__):
            self.assertEqual(asyncio.run(batch(items)), ["small", "large", "cold"])
        self.assertEqual(order, ["cold", "large", "small"])
        asyncio.run(batch(items[::-1]))
        self.assertEqual(order[3:], ["small", "cold", "large"])

    def test_warm_affinity_and_parallel_workers(self):
        pool = self.pool("ab")
        barrier = threading.Barrier(2, timeout=3)

        def execute(worker):
            barrier.wait()
            return worker.device

        async def batch():
            return await asyncio.gather(*(pool.run(execute, a, 100, a, _loaded) for a in ("hot", "hot")))

        self.assertEqual(asyncio.run(batch()), ["b", "a"])

    def test_cancel_and_drain(self):
        pool = self.pool()
        release = threading.Event()
        ran = []

        async def batch():
            loop = asyncio.get_running_loop()
            started = asyncio.Event()

            def block(worker):
                loop.call_soon_threadsafe(started.set)
                if not release.wait(3):
                    raise TimeoutError
                ran.append("done")

            active = asyncio.create_task(pool.run(block, "active", 1, None, _loaded))
            await asyncio.wait_for(started.wait(), 3)
            queued = asyncio.create_task(pool.run(lambda w: ran.append("bad"), "queued", 1, None, _loaded))
            drain = asyncio.create_task(pool.drain())
            await asyncio.sleep(0)
            queued.cancel()
            active.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await queued
            self.assertFalse(active.done())
            self.assertFalse(drain.done())
            release.set()
            await asyncio.wait_for(drain, 3)
            with self.assertRaises(asyncio.CancelledError):
                await active

        asyncio.run(batch())
        self.assertEqual(ran, ["done"])

    def test_errors_release_slot(self):
        pool = self.pool()

        def fail(*args):
            raise ValueError("expected")

        async def batch():
            return await asyncio.gather(
                pool.run(fail, "probe", 1, "model", fail),
                pool.run(fail, "thread", 2, None, _loaded),
                pool.run(lambda w: w.device, "success", 1, None, _loaded),
                return_exceptions=True,
            )

        first, second, last = asyncio.run(batch())
        self.assertIsInstance(first, ValueError)
        self.assertIsInstance(second, ValueError)
        self.assertEqual(last, "a")


if __name__ == "__main__":
    unittest.main()
