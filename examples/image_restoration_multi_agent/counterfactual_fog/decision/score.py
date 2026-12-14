"""Teacher force all 16 action paths from the same multimodal prefix using a forked hybrid cache."""

import copy
import json

from plan import FROZEN, features, inputs, run_dir, select
from cf_design import MODEL
from prepare import save


def fork(cache, n, device):
    import torch

    other = copy.deepcopy(cache)
    other.reorder_cache(torch.zeros(n, device=device, dtype=torch.long))
    return other


def sequence_scores(root, following, tokens, lengths):
    import torch

    first = root.float().log_softmax(-1)[tokens[:, 0]]
    rest = following.float().log_softmax(-1).gather(-1, tokens[:, 1:, None]).squeeze(-1)
    valid = torch.arange(1, tokens.shape[1], device=tokens.device)[None, :] < lengths[:, None]
    return first + rest.masked_fill(~valid, 0.0).sum(-1)


def score_one(model, proc, image, prompt, src, sites):
    import torch

    batch = proc(text=[prompt], images=[image], add_special_tokens=False, return_tensors="pt").to("cuda")
    assert batch.input_ids.shape[1] == src["prompt_length"]
    answer = torch.tensor([src["ids"]], device="cuda")
    cache, prev = None, 0
    for site in sites:
        cut = site["cut"]
        assert cut > prev or (cut == prev == 0 and cache is None)
        if cache is None:
            out = model(**batch, use_cache=True, logits_to_keep=1)
            cache = out.past_key_values
        if cut > prev:
            out = model(input_ids=answer[:, prev:cut], past_key_values=cache, use_cache=True, logits_to_keep=1)
            cache = out.past_key_values
        assert cache.get_seq_length() == src["prompt_length"] + cut
        prev = cut
        paths = list(site["paths"].values())
        lengths = torch.tensor(list(map(len, paths)), device="cuda")
        width = max(map(len, paths))
        ids = torch.tensor([p + [0] * (width - len(p)) for p in paths], device="cuda")
        # Only right padding, never scored; future tokens cannot influence the past.
        root = out.logits[0, -1]
        child = model(input_ids=ids[:, :-1], past_key_values=fork(cache, len(paths), "cuda"), use_cache=True)
        lp = sequence_scores(root, child.logits, ids, lengths)
        del child
        assert cache.get_seq_length() == src["prompt_length"] + cut
        root_ids = sorted(set(p[0] for p in paths))
        row = features(site, lp.tolist(), root.float().log_softmax(-1)[root_ids].tolist())
        if src["i"] == 0 and site["first"]:
            # Smoke check against a separate full teacher-forced pass; fail closed on drift.
            j = list(site["paths"]).index(row["top"][0])
            suffix = torch.cat((answer[:, :cut], ids[j : j + 1, : len(paths[j]) - 1]), 1)
            full = dict(batch)
            for key in ("input_ids", "mm_token_type_ids", "attention_mask"):
                extra = suffix if key == "input_ids" else torch.full_like(suffix, int(key == "attention_mask"))
                full[key] = torch.cat((batch[key], extra), 1)
            ref = model(**full, use_cache=False, logits_to_keep=len(paths[j])).logits[0].float().log_softmax(-1)
            diff = abs(float(ref.gather(-1, ids[j, : len(paths[j]), None]).sum() - lp[j]))
            assert diff < 0.5, ("separate pass drift in nats", diff)
            row["smoke_abs_logp_diff"] = diff
        yield row


def main():
    d = run_dir()
    meta, sources, sites = inputs()
    import torch
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration
    from PIL import Image

    assert torch.cuda.device_count() == 1 and meta["model"] == MODEL
    proc = AutoProcessor.from_pretrained(MODEL, local_files_only=True)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        MODEL, dtype=torch.bfloat16, device_map={"": "cuda:0"}, local_files_only=True, attn_implementation="sdpa"
    ).eval()
    scores = []
    with torch.inference_mode(), (d / "scores.jsonl").open("x") as f:
        for src in sources:
            i = src["i"]
            image = Image.open(FROZEN / f"{i:02d}.png").convert("RGB")
            for row in score_one(
                model, proc, image, (FROZEN / "prompt.txt").read_text(), src, [s for s in sites if s["i"] == i]
            ):
                print(json.dumps(row, allow_nan=False), file=f, flush=True)
                scores.append(row)
            print("scored", i, len(scores), flush=True)
    picks = select(sites, scores)
    save(d, "selected", picks)
    print("selected", len(picks), flush=True)


if __name__ == "__main__":
    main()
