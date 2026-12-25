import asyncio
import os
import tempfile
import unittest
from builtins import ExceptionGroup
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from async_eval import Requests, Settings, run_pool


class PoolTest(unittest.IsolatedAsyncioTestCase):
    async def test_refill_before_slow_tool_returns(self):
        started = []
        done = []
        release = asyncio.Event()
        active = 0

        async def run(i):
            nonlocal active
            active += 1
            self.assertLessEqual(active, 2)
            started.append(i)
            if i == 0:
                await release.wait()
            if i == 2:
                self.assertEqual(done, [1])
                release.set()
            await asyncio.sleep(0)
            done.append(i)
            active -= 1

        async with asyncio.timeout(2):
            await run_pool([(i,) for i in range(6)], 2, run, lambda: None)
        self.assertEqual(started, list(range(6)))
        self.assertCountEqual(done, started)

    async def test_failure_cancels_pending_inference(self):
        stopped = asyncio.Event()

        async def run(i):
            if i:
                raise RuntimeError("tool failure")
            try:
                await asyncio.Event().wait()
            finally:
                stopped.set()

        async with asyncio.timeout(2):
            with self.assertRaises(ExceptionGroup) as caught:
                await run_pool([(0,), (1,)], 2, run, lambda: None)
        self.assertIn("tool failure", repr(caught.exception))
        self.assertTrue(stopped.is_set())

    async def test_out_of_order_final_results(self):
        ids = set()
        release = asyncio.Event()

        async def generate(prompt, params, request_id):
            ids.add(request_id)
            if prompt == 1:
                await release.wait()
            else:
                release.set()
            output = SimpleNamespace(token_ids=[prompt, params], finish_reason="length")
            yield SimpleNamespace(finished=prompt != 3, outputs=[output])

        requests = Requests(SimpleNamespace(generate=generate))
        async with asyncio.timeout(2):
            self.assertEqual(await asyncio.gather(requests.submit(1, 12), requests.submit(2, 13)), [[1, 12], [2, 13]])
        self.assertEqual((len(ids), requests.peak, requests.tokens), (2, 2, 4))
        with self.assertRaises(RuntimeError):
            await requests.submit(3, 14)
        self.assertEqual(requests.active, 0)

    def test_protocol(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {}, clear=True):
            s = Settings.load("smoke")
            self.assertEqual((s.inflight, s.seqs, s.images), (192, 128, 48))
            root = Path(tmp)
            original = s.directory(root, "smoke")
            self.assertEqual(original, s.directory(root, "smoke"))
            os.environ["PAIR_GRAPH"] = "1"
            self.assertNotEqual(Settings.load("smoke").directory(root, "smoke"), original)
            os.environ["CUDA_VISIBLE_DEVICES"] = "0,1"
            with self.assertRaises(ValueError):
                s.directory(root, "smoke")
            os.environ["PAIR_MEMORY"] = "nan"
            with self.assertRaises(ValueError):
                Settings.load("full")
