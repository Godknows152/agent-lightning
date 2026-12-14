"""Data audit and synthetic fixtures only. Never load model weights or generate tokens."""

import ast
import os
from collections import Counter
from hashlib import sha256
from pathlib import Path

import numpy as np
from PIL import Image

from evaluate import evaluate, jsd
from intervene import outcome
from plan import FROZEN, SPLIT, features, inputs, jobs, select
from cf_design import MODEL, decode
from score import fork, sequence_scores


def test_cpu():
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "" and __debug__
    import torch
    from transformers import AutoConfig, AutoTokenizer, DynamicCache, Qwen3_5ForConditionalGeneration

    for path in Path("decision").glob("*.py"):
        ast.parse(path.read_text())
    meta, src, sites = inputs()
    config = AutoConfig.from_pretrained(MODEL, local_files_only=True)
    assert config.architectures[0] == Qwen3_5ForConditionalGeneration.__name__
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    assert len(src) == 64 and len(sites) == 1586
    for i, s in enumerate(src):
        assert sha256(Image.open(FROZEN / f"{i:02d}.png").tobytes()).hexdigest() == s["image_hash"]
        assert decode(tok, s["ids"]) == s["text"]
    cache = DynamicCache(config=config.text_config)
    for layer in cache.layers:
        if hasattr(layer, "conv_states"):
            layer.conv_states = torch.ones(1, 3, 4)
            layer.recurrent_states = torch.ones(1, 3, 4, 4)
            layer.is_conv_states_initialized = layer.is_recurrent_states_initialized = True
        else:
            layer.keys = layer.values = torch.ones(1, 2, 3, 4)
            layer.is_initialized = True
        layer.device = torch.device("cpu")
    clone = fork(cache, 16, "cpu")
    for a, b in zip(cache.layers, clone.layers, strict=True):
        for key in ("conv_states", "recurrent_states", "keys", "values"):
            if hasattr(a, key):
                assert getattr(a, key).shape[0] == 1 and getattr(b, key).shape[0] == 16
    tokens = torch.tensor([[1, 2, 0], [1, 3, 2], [3, 0, 0]])
    lp = sequence_scores(torch.zeros(4), torch.zeros(3, 2, 4), tokens, torch.tensor([2, 3, 1]))
    assert np.allclose(lp.numpy(), -np.log(4) * np.array([2, 3, 1]))
    rng = np.random.default_rng(123)
    scores = []
    for x in sites:
        p = rng.dirichlet(np.full(16, 0.16)) * 0.55
        root = np.zeros(len(set(a[0] for a in x["paths"].values())))
        for j, k in enumerate(sorted(set(a[0] for a in x["paths"].values()))):
            root[j] = sum(w for w, a in zip(p, x["paths"].values()) if a[0] == k) + 0.001
        scores.append(features(x, np.log(p), np.log(root)))
    picks = select(sites, scores)
    assert sum(x["first"] for x in picks) == sum(x["last"] for x in picks) == 64
    assert len({x["uid"] for x in picks}) == len(picks)
    index = {x["uid"]: x for x in picks}
    records = []
    fake_text = "\n</think>\n<tool_call>\n<function=restore_image>\n<parameter=action>\n{}\n</parameter>\n</function>\n</tool_call>"
    suffix = {a: tok.encode(fake_text.format(a), add_special_tokens=False) for a in meta["actions"]}
    for job, prefix in jobs(picks, src):
        x = index[job["uid"]]
        assert len(prefix) + job["budget"] == 2500 and job["budget"] > 0
        a = x["top"][0] if x["zone"] == "control" else job["arm"]
        if job["k"] == 0:
            rec = outcome(tok, src[job["i"]], x, job, prefix, suffix[a], meta["actions"], "stop")
            assert rec["action"] == a and rec["boundary"]
        records.append(dict(**job, status="ok", action=a, boundary=True, finish="stop"))
    assert len({(r["uid"], r["arm"], r["seed"]) for r in records}) == len(records)
    assert not {r["seed"] for r in records if r["k"] < SPLIT} & {r["seed"] for r in records if r["k"] >= SPLIT}
    _, winners, summary = evaluate(picks, records)
    assert summary["holdout"]["first"]["centered_delta"]["mean"] > 0
    for r in records:
        if r["k"] >= SPLIT:
            r["action"] = None
            r["status"] = "format"
    _, check, revised = evaluate(picks, records)
    assert check == winners and revised["holdout"]["first"]["paired"] == 0
    assert np.isclose(jsd(np.eye(3), np.full(3, 1 / 3)), np.log(3))
    print("CPU checks PASS: no model execution; frozen images", len(src), "sites", len(sites), "paths", 16 * len(sites))
    print("site count distribution:", dict(sorted(Counter(Counter(x["i"] for x in picks).values()).items())))
    print("planned sites", len(picks), "jobs", len(records), "per split", len(records) // 2)
    print("min budget all paths", min(2500 - x["cut"] - len(p) for x in sites for p in x["paths"].values()))


if __name__ == "__main__":
    test_cpu()
