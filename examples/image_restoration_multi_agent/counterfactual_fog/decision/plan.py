"""Fixed design: select without outcomes; disjoint discovery and evaluation seeds."""

import json
import math
import os
from pathlib import Path

import numpy as np
from prepare import BASE, FROZEN, digest, read

PIN = "0a8de0e4c80aa6edf6d5f6a2e6cc93c7a9749ec30f4276cf2818a646e57b5f84"
REPEATS = 8
SPLIT = 4
MAX_SITES = 6
MASS = 0.05
COVER = 0.60


def inputs():
    assert digest(FROZEN / "manifest.json") == PIN
    meta = json.loads((FROZEN / "manifest.json").read_text())
    assert all(digest(FROZEN / name) == sha for name, sha in meta["files"].items())
    return meta, read(FROZEN, "sources"), read(FROZEN, "sites")


def run_dir():
    d = Path(os.environ["DECISION_OUT"]).resolve(strict=True)
    assert d.parent == BASE.resolve() and d.name.startswith("run_")
    assert os.environ.get("DECISION_MANUAL") == "yes" and __debug__
    return d


def features(site, logps, root_logps):
    names = list(site["paths"])
    p = np.exp(np.array(logps, dtype=np.float64))
    mass = float(p.sum())
    assert 0 < mass <= 1.0001 and len(p) == len(names) == 16
    p /= mass
    top = np.argsort(-p, kind="stable")[:3]
    cover = float(p[top].sum())
    weights = p[top] / cover
    # Root only, unique legal token IDs; not the full Actor parameter gradient.
    roots = np.exp(np.asarray(root_logps, dtype=np.float64))
    assert mass <= roots.sum() + 1e-5 <= 1.0002
    r = roots / roots.sum()
    h = lambda v: float(-v @ np.log(np.maximum(v, 1e-300)))
    grad = -r * (np.log(np.maximum(r, 1e-300)) + h(r)) / math.log(len(r))
    proxy = mass * cover * h(weights) * float(np.linalg.norm(grad))
    return dict(
        uid=site["uid"],
        mass=mass,
        cover=cover,
        top=[names[t] for t in top],
        weights=weights.tolist(),
        probs=dict(zip(names, p.tolist())),
        entropy=h(p),
        top_entropy=h(weights),
        root_mass=float(roots.sum()),
        root_entropy=h(r),
        root_grad=float(np.linalg.norm(grad)),
        proxy=proxy,
        eligible=mass >= MASS and cover >= COVER and proxy > 0.0,
    )


def select(sites, scores):
    idx = {x["uid"]: x for x in scores}
    assert len(idx) == len(scores) == len(sites)
    chosen = []
    for i in sorted({x["i"] for x in sites}):
        rows = [dict(x, **{k: v for k, v in idx[x["uid"]].items() if k != "uid"}) for x in sites if x["i"] == i]
        controls = [x for x in rows if x["zone"] == "control"]
        assert sum(x["first"] for x in controls) == sum(x["last"] for x in controls) == 1
        # All noncontrols can compete. Preserve three regions between first and last when possible.
        pool = sorted(
            (x for x in rows if x["zone"] != "control"), key=lambda x: (not x["eligible"], -x["proxy"], x["j"])
        )
        lo, hi = controls[0]["cut"], controls[-1]["cut"]
        picks = list(controls)
        for k in range(3):
            sub = [x for x in pool if x["zone"] == "inside" and x["eligible"] and (x["cut"] - lo) * 3 // (hi - lo) == k]
            if sub:
                picks.append(sub[0])
        picks += [x for x in pool if x not in picks][: MAX_SITES - len(picks)]
        assert len(picks) == min(MAX_SITES, len(rows))
        chosen.extend(picks)
    return chosen


def jobs(picks, sources):
    for x in picks:
        i = x["i"]
        assert sources[i]["i"] == i
        before = sources[i]["ids"][: x["cut"]]
        for k in range(REPEATS):
            for a in x["top"]:
                forced = before + x["paths"][a]
                yield dict(uid=x["uid"], i=i, k=k, arm=a, seed=913000 + i * 100 + k, budget=2500 - len(forced)), forced
