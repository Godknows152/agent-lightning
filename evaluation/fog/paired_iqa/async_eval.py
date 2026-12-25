"""Optional continuous fog evaluation. Importable without CUDA or vLLM."""

import asyncio
import json
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    inflight: int
    seqs: int
    memory: float
    graph: bool
    prefix: bool
    tool_batch: int
    images: int

    @classmethod
    def load(cls, mode: str):
        def flag(key):
            value = os.getenv(key, "0")
            if value not in ("0", "1"):
                raise ValueError(key)
            return value == "1"

        s = cls(
            int(os.getenv("PAIR_INFLIGHT", "192")),
            int(os.getenv("PAIR_SEQS", "128")),
            float(os.getenv("PAIR_MEMORY", "0.70")),
            flag("PAIR_GRAPH"),
            flag("PAIR_PREFIX"),
            int(os.getenv("PAIR_TOOL_BATCH", "1")),
            200 if mode == "full" else int(os.getenv("PAIR_IMAGES", "1" if mode == "check" else "48")),
        )
        if not (
            1 <= s.inflight <= 256
            and 1 <= s.seqs <= 192
            and 0.38 <= s.memory <= 0.80
            and 1 <= s.images <= 200
            and s.tool_batch in (1, 2, 4, 8)
        ):
            raise ValueError(s)
        return s

    def directory(self, root: Path, mode: str) -> Path:
        dst = root / (
            f"{mode}_async_i{self.inflight}_s{self.seqs}_m{self.memory}_g{int(self.graph)}"
            f"_p{int(self.prefix)}_t{self.tool_batch}_n{self.images}"
        )
        dst.mkdir(exist_ok=True)
        path = dst / "protocol.json"
        protocol = {"version": 1, **asdict(self), "devices": os.getenv("CUDA_VISIBLE_DEVICES")}
        if path.exists():
            if json.loads(path.read_text()) != protocol:
                raise ValueError(f"Incompatible evaluation protocol: {path}")
        elif any(dst.iterdir()):
            raise ValueError(f"Unidentified evaluation directory: {dst}")
        else:
            path.write_text(json.dumps(protocol, indent=2) + "\n")
        print("async output:", dst)
        return dst

    def engine(self, hf):
        from vllm.engine.arg_utils import AsyncEngineArgs
        from vllm.v1.engine.async_llm import AsyncLLM

        args = AsyncEngineArgs(
            model=str(hf),
            dtype="bfloat16",
            tensor_parallel_size=1,
            max_model_len=8192,
            gpu_memory_utilization=self.memory,
            max_num_seqs=self.seqs,
            enforce_eager=not self.graph,
            enable_prefix_caching=self.prefix,
            limit_mm_per_prompt={"image": 1, "video": 0},
            generation_config="vllm",
        )
        return AsyncLLM.from_engine_args(args)


class Requests:
    """Use the native vLLM scheduler, not an application-level round barrier."""

    def __init__(self, engine):
        self.engine = engine
        self.count = self.tokens = self.active = self.peak = 0
        self.seconds = 0.0

    async def submit(self, request, params):
        self.count += 1
        self.active += 1
        self.peak = max(self.active, self.peak)
        start = time.monotonic()
        request_id = f"fog-{self.count}"
        result = None
        try:
            async for result in self.engine.generate(request, params, request_id):
                pass
            if result is None or not result.finished or len(result.outputs) != 1:
                raise RuntimeError(f"Incomplete vLLM response: {request_id}")
            output = result.outputs[0]
            if output.finish_reason not in ("stop", "length"):
                raise RuntimeError(f"Unexpected vLLM finish: {request_id} {output.finish_reason}")
            tokens = list(output.token_ids)
            self.tokens += len(tokens)
            return tokens
        finally:
            self.active -= 1
            self.seconds += time.monotonic() - start


async def run_pool(jobs, width, run, guard=None):
    """Each worker claims a new trajectory immediately; fail the entire pool on errors."""
    pending = iter(jobs)
    if width < 1:
        raise ValueError("Empty worker pool")
    if not jobs:
        return

    async def worker():
        for job in pending:
            await run(*job)

    async def monitor():
        while True:
            await asyncio.sleep(5)
            await asyncio.to_thread(guard)

    async with asyncio.TaskGroup() as tasks:
        if guard:
            await asyncio.to_thread(guard)
            watcher = tasks.create_task(monitor())
        workers = [tasks.create_task(worker()) for _ in range(min(len(jobs), width))]
        await asyncio.wait(workers)
        if guard:
            watcher.cancel()
        if any(task.cancelled() for task in workers):
            raise RuntimeError("Trajectory unexpectedly cancelled")
