"""Freeze CPU-only inputs; never touch the original soft intervention run."""

import io
import json
import os
import re
from collections import Counter
from hashlib import sha256
from pathlib import Path

from cf_design import DATA, MODEL, branch, decode, positions, prompt

SOURCE = Path(os.environ["CF_ROOT"]) / "trial03"
BASE = SOURCE.parent.parent / "1213_decision"
FROZEN = BASE / "inputs_v1"


def read(d, name):
    with (d / (name + ".jsonl")).open() as f:
        return [json.loads(s) for s in f]


def save(d, name, rows):
    with (d / (name + ".jsonl")).open("x") as f:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False, allow_nan=False), file=f)


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def paths_for(tok, ids, text, site, actions):
    cut = site["cut"]
    start, end = site["span"]
    prefix = decode(tok, ids[:cut])
    assert text.startswith(prefix) and len(prefix) <= start
    pieces = []
    cursor = len(prefix)
    for token in ids[cut:]:
        piece = decode(tok, [token])
        assert piece and text.startswith(piece, cursor)
        cursor += len(piece)
        pieces.append(piece)
        if cursor >= end:
            break
    paths = {}
    for name in actions:
        target = text[len(prefix) : start] + name + text[end:cursor]
        suffix = target
        n = 0
        for piece in pieces:
            if not suffix.startswith(piece):
                break
            suffix = suffix[len(piece) :]
            n += 1
        path = ids[cut : cut + n] + tok.encode(suffix, add_special_tokens=False)
        assert decode(tok, path) == target and cut + len(path) < 2500
        paths[name] = path
    assert paths[text[start:end]] == ids[cut : cut + len(pieces)]
    assert sorted({v[0] for v in paths.values()}) == site["forks"][0][1]
    assert not any(p == q[: len(p)] for a, p in paths.items() for b, q in paths.items() if a != b)
    return paths, cursor


def prepare():
    import pyarrow.parquet as pq
    from PIL import Image
    from transformers import AutoProcessor

    assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    proc = AutoProcessor.from_pretrained(MODEL, local_files_only=True)
    tok = proc.tokenizer
    msg, actions = prompt(proc)
    design = json.loads((SOURCE / "design.json").read_text())
    assert msg == (SOURCE / "prompt.txt").read_text() and actions == design["actions"]
    assert design["model"] == MODEL and design["files"]["cf_design.py"] == digest(Path("cf_design.py"))
    rows = pq.read_table(DATA, columns=["images", "extra_info"]).slice(0, 64).to_pylist()
    refs = read(SOURCE, "inputs")
    selected = [s for s in read(SOURCE, "source") if s["positions"]]
    by_id = {s["i"]: s for s in selected}
    assert len(rows) == len(selected) == len(refs) == 64 and sorted(by_id) == list(range(64))
    pat = re.compile(r"(?<![A-Za-z0-9_])(?:" + "|".join(map(re.escape, actions)) + r")(?![A-Za-z0-9_])")
    sites, images, selected_rows = [], [], []
    for i, (ref, row) in enumerate(zip(refs, rows, strict=True)):
        data = row["images"][0]["bytes"]
        image = Image.open(io.BytesIO(data)).convert("RGB")
        assert image.size == (512, 512) and sha256(image.tobytes()).hexdigest() == ref["hash"]
        assert i == ref["i"] and row["extra_info"]["sample_id"] == ref["sample"]
        images.append(image)
        rec = by_id[i]
        ids, text = rec["ids"], rec["text"]
        assert text == decode(tok, ids) and positions(tok, ids, actions) == (rec["positions"], rec["reason"])
        if i == 0:
            batch = proc(images=[image], text=[msg], add_special_tokens=False, return_tensors="pt")
            print("processor keys", list(batch.keys()), batch.input_ids.shape, rec["prompt_length"])
            assert batch.input_ids.shape[1] == rec["prompt_length"] and "mm_token_type_ids" in batch
        selected_rows.append(dict(rec, image_hash=ref["hash"], sample=ref["sample"]))
        body = text.split("</think>")[0]
        first, last = [rec["positions"][tag]["cut"] for tag in ("first", "last")]
        hits = list(pat.finditer(body))
        for j, m in enumerate(hits):
            site = branch(tok, ids, text, m.span(), m[0], actions)
            paths, end = paths_for(tok, ids, text, site, actions)
            cut = site["cut"]
            zone = "before" if cut < first else "after" if cut > last else "inside" if first < cut < last else "control"
            sites.append(
                dict(
                    i=i,
                    j=j,
                    uid=f"{i}:{j}",
                    name=m[0],
                    cut=cut,
                    span=site["span"],
                    surface_end=end,
                    first=cut == first,
                    last=cut == last,
                    zone=zone,
                    relative=m.start() / len(body),
                    paths=paths,
                )
            )
    assert len(sites) == 1586 and sum(x["first"] for x in sites) == sum(x["last"] for x in sites) == 64
    assert len({(x["i"], x["cut"]) for x in sites}) == len(sites)
    assert len({x["hash"] for x in refs}) == 64
    FROZEN.mkdir(exist_ok=False, parents=True)
    for i, im in enumerate(images):
        im.save(FROZEN / f"{i:02d}.png")
    (FROZEN / "prompt.txt").write_text(msg)
    save(FROZEN, "sources", selected_rows)
    save(FROZEN, "sites", sites)
    meta = dict(
        model=MODEL,
        actions=actions,
        source=str(SOURCE),
        source_hashes={f: digest(SOURCE / f) for f in ["source.jsonl", "inputs.jsonl", "prompt.txt", "design.json"]},
        count=len(sites),
        zones=Counter(x["zone"] for x in sites),
        files={p.name: digest(p) for p in sorted(FROZEN.iterdir())},
    )
    (FROZEN / "manifest.json").write_text(json.dumps(meta, indent=2))
    print(FROZEN, meta["zones"], digest(FROZEN / "manifest.json"))


if __name__ == "__main__":
    prepare()
