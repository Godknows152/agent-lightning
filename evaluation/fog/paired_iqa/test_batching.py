import asyncio
import unittest

from batching import Batch


class BatchTest(unittest.IsolatedAsyncioTestCase):
    async def test_variable_turns(self):
        sizes = []

        def infer(requests, params):
            sizes.append(len(requests))
            return list(zip(requests, params))

        batch = Batch(5, infer)

        async def trajectory(index):
            for turn in range(index):
                await asyncio.sleep(0)
                self.assertEqual(await batch.submit(index, turn), (index, turn))

        async with asyncio.timeout(2), asyncio.TaskGroup() as group:
            for index in reversed(range(5)):
                group.create_task(trajectory(index)).add_done_callback(batch.finish)
        self.assertEqual(sizes, [4, 3, 2, 1])

    async def test_incomplete_results(self):
        batch = Batch(3, lambda req, params: [1])
        async with asyncio.timeout(2):
            results = await asyncio.gather(*(batch.submit(i, i) for i in range(3)), return_exceptions=True)
        self.assertTrue(all(isinstance(x, ValueError) for x in results))
