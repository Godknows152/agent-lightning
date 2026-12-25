"""Evaluation-only admission control below RestorationTool's caches and retry boundary."""

import asyncio
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import uuid4

from PIL import Image

# Only the candidate adapter has a reviewed BCHW path. Never infer support from an action name alone.
_BATCH_MODELS = {
    "nafnet_denoise",
    "focal_dehaze",
    "focal_desnow",
    "mb_taylorformer_dehaze",
}


@dataclass(eq=False)
class _Call:
    action: str | None
    image: str
    directory: str
    instance: str
    key: tuple | None
    deadline: float
    result: asyncio.Future


class ToolPipeline:
    """One FIFO dispatcher for the eval GPU, coalescing matching calls up to a finite deadline.

    Enter once around the trajectory task group. The native tool still owns private scratch files,
    retries, caching/single-flight, scoring, rewards, state updates and observations.
    """

    def __init__(
        self, tool: Any, *, capacity: int, batch_size: int = 1, wait_ms: float = 5
    ):
        if capacity < 1 or batch_size < 1 or not math.isfinite(wait_ms) or wait_ms < 0:
            raise ValueError("Invalid tool queue capacity, batch size or wait time")
        self.tool = tool
        self.batch_size = min(batch_size, capacity)
        self.wait = wait_ms / 1000
        self.slots = asyncio.Semaphore(capacity)
        self.pending: list[_Call] = []
        self.changed = asyncio.Event()
        self.closed = True
        self.worker = None
        self.stats = dict(
            identity=0,
            native=0,
            candidate_batches=0,
            candidate_images=0,
            max_batch=0,
            queue_peak=0,
        )

    async def __aenter__(self):
        self.native_action = self.tool._run_action_and_score
        self.native_identity = self.tool._aget_iqa_scores
        self.tool._run_action_and_score = self._action
        self.tool._aget_iqa_scores = self._identity
        self.closed = False
        self.task = asyncio.create_task(self._dispatch())
        return self

    async def __aexit__(self, *exc):
        self.closed = True
        self.changed.set()
        try:
            await self.task
        finally:
            self.tool._run_action_and_score = self.native_action
            self.tool._aget_iqa_scores = self.native_identity
            if self.worker is not None:
                await asyncio.to_thread(self.worker.stop)

    async def _identity(self, image_path: str):
        return await self._submit(None, image_path, "", "")

    async def _action(
        self, action: str, current_image: str, output_dir: str, instance_id: str
    ):
        return await self._submit(action, current_image, output_dir, instance_id)

    async def _submit(
        self, action: str | None, image: str, directory: str, instance: str
    ):
        async with self.slots:
            if self.closed:
                raise RuntimeError("Tool queue is closed")
            key = None
            if action is not None and self.batch_size > 1:
                model = self.tool.candidate_tool_runtimes.get(action, {}).get("model")
                if model in _BATCH_MODELS:
                    with Image.open(image) as src:
                        key = (action, model, src.size)
            loop = asyncio.get_running_loop()
            call = _Call(
                action,
                image,
                directory,
                instance,
                key,
                loop.time() + self.wait,
                loop.create_future(),
            )
            self.pending.append(call)
            self.stats["queue_peak"] = max(self.stats["queue_peak"], len(self.pending))
            self.changed.set()
            try:
                return await asyncio.shield(call.result)
            except asyncio.CancelledError:
                # Never let the native TemporaryDirectory disappear beneath an in-flight thread.
                if call in self.pending:
                    self.pending.remove(call)
                    self.changed.set()
                else:
                    await asyncio.gather(call.result, return_exceptions=True)
                raise

    async def _dispatch(self) -> None:
        while self.pending or not self.closed:
            self.changed.clear()
            if not self.pending:
                await self.changed.wait()
                continue
            first = self.pending[0]
            calls = [first]
            if first.key is not None:
                calls = [c for c in self.pending if c.key == first.key][
                    : self.batch_size
                ]
                remaining = first.deadline - asyncio.get_running_loop().time()
                if len(calls) < self.batch_size and remaining > 0 and not self.closed:
                    try:
                        await asyncio.wait_for(self.changed.wait(), remaining)
                    except asyncio.TimeoutError:
                        pass
                    continue
            for call in calls:
                self.pending.remove(call)
            try:
                # First use may load the entire runtime. Keep it off the vLLM event loop.
                pool = await asyncio.to_thread(lambda: self.tool.runtime_pool)
                if first.key is not None:
                    self.stats["candidate_batches"] += 1
                    self.stats["candidate_images"] += len(calls)
                    self.stats["max_batch"] = max(self.stats["max_batch"], len(calls))
                    results = await pool.run(
                        lambda worker: self._restore(worker, calls),
                        action=first.action,
                        image=first.image,
                        model=first.key[1],
                    )
                    if len(results) != len(calls):
                        raise RuntimeError("Candidate batch cardinality mismatch")
                    for call, result in zip(calls, results, strict=True):
                        try:
                            scores = await self.native_identity(result["output_path"])
                            call.result.set_result((result, scores))
                        except Exception as error:
                            call.result.set_exception(error)
                elif first.action is None:
                    self.stats["identity"] += 1
                    first.result.set_result(await self.native_identity(first.image))
                else:
                    self.stats["native"] += 1
                    first.result.set_result(
                        await self.native_action(
                            first.action, first.image, first.directory, first.instance
                        )
                    )
            except Exception as error:
                for call in calls:
                    if not call.result.done():
                        call.result.set_exception(error)

    def _restore(self, worker: Any, calls: list[_Call]) -> list[dict]:
        """Reuse the native deadline-aware JSONL transport, with one lazy child for all candidates."""
        from verl.tools.candidate_pool import _Worker

        if self.worker is None:
            self.worker = _Worker()
        deadline = time.monotonic() + self.tool.candidate_timeout_seconds
        action, model, _ = calls[0].key
        runtime = self.tool.candidate_tool_runtimes[action]
        command = (
            sys.executable,
            str(Path(__file__).with_name("candidate_worker.py")),
            str(self.tool.restoration_entrypoint),
            str(self.tool.external_tools_root),
            str(worker.device),
        )
        inputs = [str(Path(c.image).resolve()) for c in calls]
        outputs = [
            str(Path(c.directory).resolve() / f"{uuid4().hex}.png") for c in calls
        ]
        try:
            self.worker.warm(command, "paired_candidates", deadline)
            metadata = self.worker.request(
                dict(
                    request_id=uuid4().hex,
                    model=model,
                    repo=runtime["repo"],
                    checkpoint=runtime["checkpoint"],
                    input=inputs,
                    output=outputs,
                ),
                deadline,
            )
            if not all(Path(path).is_file() for path in outputs):
                raise FileNotFoundError("Candidate worker produced an incomplete batch")
        except BaseException:
            self.worker.stop()
            raise
        return [
            dict(
                output_path=path,
                adapter="candidate",
                model=model,
                metadata={**metadata, "output_path": path},
            )
            for path in outputs
        ]
