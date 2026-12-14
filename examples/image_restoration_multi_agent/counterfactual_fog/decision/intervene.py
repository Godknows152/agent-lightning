"""Continue from fully forced name paths, keeping the source token prefix unchanged."""

import json
import re
from itertools import islice

from plan import FROZEN, REPEATS, inputs, jobs, run_dir, select
from cf_design import MODEL, classify, decode
from prepare import read


def outcome(tok, source, site, job, prefix, ids, actions, finish):
    text = decode(tok, prefix + ids)
    start = site["span"][0]
    expected = source["text"][:start] + job["arm"] + source["text"][site["span"][1] : site["surface_end"]]
    assert text.startswith(expected)
    end = start + len(job["arm"])
    boundary = not re.match("[A-Za-z0-9_]", text[end : end + 1])
    action, status = classify(text, actions)
    return dict(**job, ids=ids, finish=finish, action=action, status=status, boundary=boundary)


def main():
    d = run_dir()
    meta, sources, sites = inputs()
    picks = read(d, "selected")
    assert picks == select(sites, read(d, "scores"))
    lookup = {x["uid"]: x for x in picks}
    from PIL import Image
    from transformers import AutoProcessor
    from vllm import LLM, SamplingParams

    tok = AutoProcessor.from_pretrained(MODEL, local_files_only=True).tokenizer
    message = tok.encode((FROZEN / "prompt.txt").read_text(), add_special_tokens=False)
    images = [Image.open(FROZEN / f"{i:02d}.png").convert("RGB") for i in range(64)]
    runner = LLM(
        model=MODEL,
        tensor_parallel_size=1,
        dtype="bfloat16",
        max_model_len=4608,
        gpu_memory_utilization=0.78,
        max_num_seqs=128,
        max_num_batched_tokens=8192,
        limit_mm_per_prompt={"image": 1, "video": 0},
        seed=42,
        generation_config="vllm",
        async_scheduling=False,
        enable_chunked_prefill=False,
        enable_prefix_caching=False,
        enforce_eager=True,
        disable_log_stats=True,
    )
    pending = jobs(picks, sources)
    done = 0
    with (d / "continuations.jsonl").open("x") as f:
        while batch := list(islice(pending, 24 if done == 0 else 384)):
            requests = [
                dict(prompt_token_ids=message + prefix, multi_modal_data={"image": images[j["i"]]})
                for j, prefix in batch
            ]
            params = [
                SamplingParams(
                    temperature=1.0,
                    top_p=1.0,
                    top_k=-1,
                    seed=j["seed"],
                    max_tokens=j["budget"],
                    skip_special_tokens=False,
                )
                for j, _ in batch
            ]
            answers = runner.generate(requests, params, use_tqdm=False)
            for (job, prefix), answer in zip(batch, answers, strict=True):
                src = sources[job["i"]]
                assert len(answer.prompt_token_ids) == src["prompt_length"] + len(prefix)
                assert list(answer.prompt_token_ids[-len(prefix) :]) == prefix
                out = answer.outputs[0]
                ids = list(out.token_ids)
                assert 0 < len(ids) <= job["budget"] and out.finish_reason in ("length", "stop")
                row = outcome(tok, src, lookup[job["uid"]], job, prefix, ids, meta["actions"], out.finish_reason)
                print(json.dumps(row), file=f)
                done += 1
            f.flush()
            print("saved", done, "/", len(picks) * 3 * REPEATS, flush=True)
    assert done == len(picks) * 3 * REPEATS


if __name__ == "__main__":
    main()
