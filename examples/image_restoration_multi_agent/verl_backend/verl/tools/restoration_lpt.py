"""Work-conserving longest-processing-time scheduling for restoration replicas."""

import asyncio
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from time import perf_counter
from typing import Any


@dataclass(eq=False)
class _Job:
    fn: Callable
    action: str
    pixels: int
    model: str | None
    is_loaded: Callable[[str, str], bool]
    result: asyncio.Future
    waiter: asyncio.Future


class LPTScheduler:
    """One event loop at a time; only the runtime estimates survive across batches."""

    def __init__(self, workers: Sequence[Any], executor: ThreadPoolExecutor, run_with_worker: Callable):
        if not workers:
            raise ValueError("LPT requires at least one worker")
        self._idle = list(workers)
        self._executor = executor
        self._run_with_worker = run_with_worker
        self._pending: list[_Job] = []
        self._running: set[_Job] = set()
        self._scheduled = False
        self._history: dict[tuple[str, bool], float] = {}

    async def run(self, fn: Callable, action: str, pixels: int, model: str | None, is_loaded: Callable) -> Any:
        """Batch same-tick submissions; never release input files while a thread still uses them."""
        if pixels <= 0:
            raise ValueError("pixels must be positive")
        loop = asyncio.get_running_loop()
        result = loop.create_future()
        job = _Job(fn, action, pixels, model, is_loaded, result, asyncio.shield(result))
        self._pending.append(job)
        self._schedule()
        try:
            return await job.waiter
        except asyncio.CancelledError:
            if job in self._pending:
                self._pending.remove(job)
                job.result.cancel()
            while not job.result.done():
                try:
                    await asyncio.wait([job.result])
                except asyncio.CancelledError:
                    continue
            if not job.result.cancelled():
                job.result.exception()  # consume any late failure; cancellation wins
            raise

    async def drain(self) -> None:
        """After stopping submissions, wait for queued and in-flight callbacks before unload."""
        await asyncio.sleep(0)  # allow already-created run() tasks to register
        while self._pending or self._running:
            await asyncio.wait([j.result for j in (*self._pending, *self._running)])

    def _schedule(self) -> None:
        if self._pending and self._idle and not self._scheduled:
            self._scheduled = True
            asyncio.get_running_loop().call_soon(self._dispatch)

    @staticmethod
    def _scale(job: _Job, cold: bool) -> float:
        # Allow a fixed cost (especially for process startup) plus pixel-dependent compute.
        return (3.0 if cold else 0.25) + job.pixels / 1_000_000

    def _dispatch(self) -> None:
        self._scheduled = False
        while self._pending and self._idle:
            choices = []
            for job in self._pending.copy():
                if job.waiter.cancelled():
                    self._pending.remove(job)
                    job.result.cancel()
                    continue
                try:
                    index = None
                    if job.model is not None:
                        index = next((i for i, w in enumerate(self._idle) if job.is_loaded(w.device, job.model)), None)
                    cold = job.model is not None and index is None
                    estimate = self._history.get((job.action, cold), 1.0) * self._scale(job, cold)
                    choices.append((estimate, index or 0, job, cold))
                except Exception as exc:
                    self._pending.remove(job)
                    job.result.set_exception(exc)
            if not choices:
                break
            _, index, job, cold = max(choices, key=lambda choice: choice[0])
            self._pending.remove(job)
            worker = self._idle.pop(index)
            try:
                future = asyncio.get_running_loop().run_in_executor(self._executor, self._execute, worker, job.fn)
            except Exception as exc:
                self._idle.append(worker)
                job.result.set_exception(exc)
                continue
            self._running.add(job)
            future.add_done_callback(partial(self._finish, worker, job, cold))

    def _execute(self, worker: Any, fn: Callable) -> tuple[Any, float]:
        start = perf_counter()
        result = self._run_with_worker(worker, fn)
        return result, perf_counter() - start

    def _finish(self, worker: Any, job: _Job, cold: bool, future: asyncio.Future) -> None:
        self._running.remove(job)
        self._idle.append(worker)
        try:
            result, elapsed = future.result()
        except asyncio.CancelledError:
            job.result.cancel()
        except Exception as exc:
            job.result.set_exception(exc)
        else:
            key = (job.action, cold)
            sample = elapsed / self._scale(job, cold)
            self._history[key] = 0.7 * self._history.get(key, sample) + 0.3 * sample
            job.result.set_result(result)
        self._schedule()
