"""Rendezvous on the next model call, including early termination and failures."""

import asyncio


class Batch:
    def __init__(self, size, infer):
        self.active = size
        self.infer = infer
        self.pending = []
        self.failure = None

    async def submit(self, request, params):
        if self.failure:
            raise self.failure
        future = asyncio.get_running_loop().create_future()
        self.pending.append((request, params, future))
        self.flush()
        return await future

    def finish(self, task):
        self.active -= 1
        if task.cancelled() or task.exception():
            self.failure = task.exception() if not task.cancelled() else RuntimeError("trajectory cancelled")
        self.flush()

    def flush(self):
        if not self.pending or (not self.failure and len(self.pending) != self.active):
            return
        pending, self.pending = self.pending, []
        requests, params, futures = zip(*pending)
        try:
            if self.failure:
                raise self.failure
            outputs = self.infer(list(requests), list(params))
            if len(outputs) != len(futures):
                raise ValueError("vLLM result count mismatch")
        except Exception as exc:
            self.failure = exc
            for future in futures:
                if not future.done():
                    future.set_exception(exc)
            return
        for future, output in zip(futures, outputs):
            if not future.done():
                future.set_result(output)
