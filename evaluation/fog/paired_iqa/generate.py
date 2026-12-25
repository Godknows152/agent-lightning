"""Run frozen fog policies through the native tool loop, without Ray or a trainer."""

import asyncio
import copy
import hashlib
import io
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pyarrow.parquet as pq
import yaml
from batching import Batch
from outcome import validate_outcome
from hydra import compose, initialize_config_dir
from PIL import Image
from safetensors import safe_open
from transformers import AutoProcessor
from verl.experimental.agent_loop.agent_loop import DictConfigWrap
from verl.experimental.agent_loop.tool_agent_loop import ToolAgentLoop
from verl.utils.dataset.rl_dataset import RLHFDataset
from verl.workers.rollout.replica import TokenOutput
from verl.workers.rollout.utils import qwen2_5_vl_dedup_image_tokens

BASE = Path(__file__).resolve().parents[3] / "examples/image_restoration_multi_agent/old_verl_grpo"


def guard(first=False, memory=0.38):
    result = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            os.environ["CUDA_VISIBLE_DEVICES"],
            "--query-gpu=memory.free,utilization.gpu,memory.total",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        timeout=15,
    )
    values = [list(map(int, line.split(","))) for line in result.splitlines()]
    if (
        len(values) != 2
        or any(free < (46080 if first else 12288) or (first and util > 50) for free, util, total in values)
        or (first and values[0][0] < memory * values[0][2] + 12288)
    ):
        raise RuntimeError(f"Insufficient shared GPU headroom: {values}")
    if first:
        print("GPU free MiB, utilization, total MiB:", values)


class RecordingLoop(ToolAgentLoop):
    async def _release_tool_instances(self, agent_data):
        try:
            key = agent_data.tool_instances.get("restore_image")
            if key is not None:
                tool = self.tools["restore_image"]
                self.summary = tool._build_trajectory_summary(key, tool.get_instance_state(key))
        finally:
            await super()._release_tool_instances(agent_data)


class Server:
    def __init__(self, processor, hf, check, width, continuous=False):
        self.processor = processor
        self.check = check
        self.continuous = continuous
        if not check and not continuous:
            from vllm import LLM

            self.engine = LLM(
                model=str(hf),
                dtype="bfloat16",
                tensor_parallel_size=1,
                gpu_memory_utilization=0.38,
                max_model_len=8192,
                max_num_seqs=width,
                enforce_eager=True,
                limit_mm_per_prompt={"image": 1, "video": 0},
                generation_config="vllm",
                enable_prefix_caching=False,
            )

    def infer(self, requests, params):
        guard()
        start = time.monotonic()
        results = self.engine.generate(requests, params, use_tqdm=False)
        print(f"batch={len(results)} seconds={time.monotonic()-start:.2f}")
        return [list(result.outputs[0].token_ids) for result in results]

    async def generate(self, prompt_ids, sampling_params, image_data, **kwargs):
        ids = qwen2_5_vl_dedup_image_tokens(prompt_ids, self.processor)
        if len(image_data) != 1 or ids.count(self.processor.image_token_id) != 1:
            raise ValueError("Expected one active image")
        seed = self.seed + len(self.turns)
        if self.check:
            tokens = self.processor.tokenizer.encode("no action", add_special_tokens=False)
        else:
            from vllm import SamplingParams

            params = SamplingParams(
                seed=seed, temperature=1.0, top_p=1.0, top_k=-1, max_tokens=sampling_params["max_new_tokens"]
            )
            if self.continuous:
                from vllm.sampling_params import RequestOutputKind

                params.output_kind = RequestOutputKind.FINAL_ONLY
            request = {"prompt_token_ids": ids, "multi_modal_data": {"image": image_data}}
            tokens = await self.batch.submit(request, params)
        self.turns.append({"seed": seed, "tokens": tokens, "text": self.processor.tokenizer.decode(tokens)})
        return TokenOutput(token_ids=tokens)


def config_for(dst):
    with initialize_config_dir(version_base=None, config_dir=str(BASE / "config/fog/v4.1.4")):
        cfg = compose(config_name="fog_config_2gpu_1214_branch_entropy_9b_r19")
    mt = cfg.actor_rollout_ref.rollout.multi_turn
    tools = yaml.safe_load(Path(mt.tool_config_path).read_text())
    runtime = tools["tools"][0]["config"]
    for key in ("output_dir", "tool_result_cache_dir", "identity_iqa_cache_dir"):
        runtime[key] = str(dst / key)
    for key in ("worker_devices", "model_devices", "iqa_devices"):
        runtime[key] = ["cuda:1"]
    runtime.update(device="cuda:1", iqa_device="cuda:1")
    mt.tool_config_path = str(dst / "tools.yaml")
    Path(mt.tool_config_path).write_text(yaml.safe_dump(tools))
    return cfg


async def main(root, model, mode):
    started = time.monotonic()
    settings = None
    if os.getenv("PAIR_ENGINE", "sync") == "async":
        from async_eval import Requests, Settings, run_pool
        from tool_pipeline import ToolPipeline

        settings = Settings.load(mode)
        width = settings.inflight
        dst = settings.directory(root, mode)
    elif os.getenv("PAIR_ENGINE", "sync") == "sync":
        width = int(os.environ.get("PAIR_WIDTH", "12"))
        if not 1 <= width <= 128:
            raise ValueError("PAIR_WIDTH must be 1..128")
        dst = root / (mode if width == 1 else f"{mode}_b{width}")
    else:
        raise ValueError("PAIR_ENGINE must be sync or async")
    dst.mkdir(exist_ok=True)
    cfg = config_for(dst)
    table = pq.read_table(cfg.data.val_files[0])
    samples = table["extra_info"].to_pylist()
    if len(samples) != 200 or len({x["sample_id"] for x in samples}) != 200:
        raise ValueError("Expected 200 unique fog images")
    if mode != "full":
        samples = samples[: settings.images if settings else (width + 2) // 3]
    out = dst / f"{model}.jsonl"
    expected = {
        (x["sample_id"], d): (x["image_path"], 1225000 + 100 * i + 10 * d)
        for i, x in enumerate(samples)
        for d in range(3)
    }
    done = set()
    if mode == "check":
        out = dst / f"check-{os.getpid()}.jsonl"
    if out.exists():
        for line in out.read_text().splitlines():
            row = json.loads(line)
            key = (row["sample_id"], row["draw"])
            if row["model"] != model or key in done or not Path(row["final"]).is_file():
                raise ValueError(key)
            if expected.get(key) != (row["original"], row["turns"][0]["seed"]):
                raise ValueError(f"Sample or seed mismatch: {key}")
            if settings:
                if any(turn["seed"] != expected[key][1] + t for t, turn in enumerate(row["turns"])):
                    raise ValueError(f"Turn seed mismatch: {key}")
                with Image.open(row["final"]) as image:
                    image.verify()
            done.add(key)
        if mode != "check" and done == expected.keys():
            print(model, "already complete", len(done))
            return
    hf = root / ("hf" + model[1:])
    if mode != "check":
        if os.environ.get("CUDA_VISIBLE_DEVICES") not in ("0,1", "0,3", "2,3"):
            raise RuntimeError("Use run.sh on the approved pair")
        step = {"r15": 140, "r19": 90}[model]
        source = BASE / f"outputs/fog/v4.1.4/2gpu/1214_branch_entropy_9b_2gpu_{model}/global_step_{step}/actor"
        with safe_open(hf / "model.safetensors", framework="pt", device="cpu") as saved:
            if saved.metadata()["source"] != str(source.resolve()) or len(saved.keys()) != 760:
                raise ValueError(hf)
        guard(first=True, memory=settings.memory if settings else 0.38)
    proc = AutoProcessor.from_pretrained(cfg.actor_rollout_ref.model.path)
    shared = Server(proc, hf, mode == "check", width, continuous=settings is not None)
    template = RecordingLoop(DictConfigWrap(cfg), shared, proc.tokenizer, proc, RLHFDataset, DictConfigWrap(cfg.data))
    if not template.current_restoration_prompt:
        raise RuntimeError("Current prompt unavailable")

    async def trajectory(i, draw, batch):
        extra = samples[i]
        loop = copy.copy(template)
        server = loop.server_manager = copy.copy(shared)
        server.batch = batch
        raw = table["images"][i].as_py()[0]["bytes"]
        original = extra["image_path"]
        if extra["tools_kwargs"]["restore_image"]["create_kwargs"]["image_path"] != original:
            raise ValueError(original)
        server.seed = 1225000 + 100 * i + 10 * draw
        server.turns = []
        loop.summary = {}
        messages = table["prompt"][i].as_py()
        content = messages[-1]["content"].removeprefix("<image>\n")
        messages[-1]["content"] = [
            {"type": "image", "image": Image.open(io.BytesIO(raw)).convert("RGB")},
            {"type": "text", "text": content},
        ]
        output = await loop.run(
            {}, raw_prompt=messages, tools_kwargs=extra["tools_kwargs"], extra_info=extra, data_source="restoration"
        )
        summary = loop.summary
        invalid = validate_outcome(summary, output.extra_fields, (extra["sample_id"], draw))
        final = summary.get("final_image", original)
        with Image.open(final) as image:
            image.verify()
        row = dict(
            model=model,
            sample_id=extra["sample_id"],
            draw=draw,
            original=original,
            final=final,
            calls=summary.get("restoration_step_count", 0),
            invalid_actions=invalid,
            status=summary.get("termination_reason", "no_tool"),
            turns=server.turns,
            summary=summary,
            prompt_image_sha256=hashlib.sha256(raw).hexdigest(),
        )
        print(model, i, draw, row["status"], summary.get("action_path"))
        with out.open("a") as stream:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())

    jobs = [(i, d) for i, x in enumerate(samples) for d in range(3) if (x["sample_id"], d) not in done]
    if settings:
        engine = None if shared.check else settings.engine(hf)
        try:
            requests = Requests(engine)
            ready = time.monotonic()
            async with ToolPipeline(
                template.tools["restore_image"], capacity=width, batch_size=settings.tool_batch, wait_ms=5
            ) as tools:
                await run_pool(jobs, width, lambda i, d: trajectory(i, d, requests), None if shared.check else guard)
            elapsed = time.monotonic() - ready
            stats = dict(
                model=model,
                trajectories=len(jobs),
                setup_s=ready - started,
                generation_s=elapsed,
                trajectories_per_min=60 * len(jobs) / elapsed,
                requests=requests.count,
                output_tokens=requests.tokens,
                peak_pending=requests.peak,
                request_seconds_sum=requests.seconds,
                tools=tools.stats,
            )
            print("async stats:", json.dumps(stats, allow_nan=False))
            with (dst / "timing.jsonl").open("a") as stream:
                stream.write(json.dumps(stats, allow_nan=False) + "\n")
        finally:
            if engine is not None:
                engine.shutdown()
        return
    for start in range(0, len(jobs), width):
        group = jobs[start : start + width]
        batch = Batch(len(group), shared.infer)
        async with asyncio.TaskGroup() as tasks:
            for i, draw in group:
                task = tasks.create_task(trajectory(i, draw, batch))
                task.add_done_callback(batch.finish)
    print("sync stats:", model, len(jobs), "trajectories, setup + generation seconds:", time.monotonic() - started)


if __name__ == "__main__":
    asyncio.run(main(Path(sys.argv[1]), *sys.argv[2:]))
