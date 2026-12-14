"""Small-sample, permutation-centered weighted JSD; no ranking on held-out seeds."""

import json
from collections import Counter, defaultdict

import numpy as np
from intervene import outcome
from plan import REPEATS, SPLIT, inputs, jobs, run_dir, select
from cf_design import MODEL
from prepare import read, save


def entropy(p):
    return -(p * np.log(np.maximum(p, 1e-300))).sum(axis=-1)


def jsd(q, w):
    return entropy(w @ q) - entropy(q) @ w


def metric(site, rows, rng):
    assert len(rows) == 3 * SPLIT
    arms = site["top"]
    valid_groups = [[r for r in rows if r["arm"] == a and r["action"]] for a in arms]
    groups = [[r["action"] for r in group] for group in valid_groups]
    n = list(map(len, groups))
    legal = sum(n)
    stats = dict(
        valid=legal,
        n=n,
        valid_rate=legal / len(rows),
        boundary_rate=sum(r["boundary"] for r in rows) / len(rows),
        forced_follow=sum(r["arm"] == r["action"] for r in rows) / legal if legal else None,
        hist=[dict(Counter(g)) for g in groups],
        raw=None,
        centered=None,
    )
    if min(n) < 3 or any(sum(r["boundary"] for r in rows if r["arm"] == a) < 3 for a in arms):
        return stats
    w = np.asarray(site["weights"])
    _, ix = np.unique(sum(groups, []), return_inverse=True)
    # Preserve each arm's legal count; invalid XML never becomes an exploratory action.
    obs = np.eye(ix.max() + 1)[ix]
    # Shuffle valid labels within each common seed, preserving paired sampling noise.
    seeds = np.array([r["seed"] for group in valid_groups for r in group])
    perm = np.tile(np.arange(legal), (512, 1))
    for seed in np.unique(seeds):
        ix_seed = np.flatnonzero(seeds == seed)
        perm[:, ix_seed] = ix_seed[rng.random((512, len(ix_seed))).argsort(1)]
    y = np.concatenate((obs[None], obs[perm]), axis=0)
    q = np.add.reduceat(y, [0, n[0], n[0] + n[1]], axis=1) / np.array(n)[None, :, None]
    val = jsd(q, w)
    assert -1e-8 <= val[0] <= entropy(w) + 1e-8
    stats.update(raw=float(val[0]), centered=float(val[0] - val[1:].mean()), null_mean=float(val[1:].mean()))
    return stats


def bootstrap(x):
    if not x:
        return None
    rng = np.random.default_rng(1213)
    means = rng.choice(x, (10000, len(x))).mean(axis=1)
    return dict(n=len(x), mean=float(np.mean(x)), ci95=np.percentile(means, [2.5, 97.5]).tolist())


def evaluate(picks, records):
    rows = defaultdict(list)
    for r in records:
        rows[r["uid"]].append(r)
    assert len(records) == len(picks) * 3 * REPEATS
    reports, images = [], []
    for i in sorted(set(x["i"] for x in picks)):
        group = []
        for x in (p for p in picks if p["i"] == i):
            data = rows[x["uid"]]
            result = {
                k: x[k]
                for k in (
                    "uid",
                    "i",
                    "j",
                    "first",
                    "last",
                    "zone",
                    "eligible",
                    "top",
                    "weights",
                    "mass",
                    "cover",
                    "proxy",
                )
            }
            for split, label in enumerate(("screen", "holdout")):
                rng = np.random.default_rng([1213, i, x["j"], split])
                result[label] = metric(x, [r for r in data if r["k"] // SPLIT == split], rng)
            reports.append(result)
            group.append(result)
        first = next(x for x in group if x["first"])
        last = next(x for x in group if x["last"])
        # Positive screen only; an image need not have a promising alternative.
        candidates = [
            x
            for x in group
            if x["zone"] != "control"
            and x["eligible"]
            and x["screen"]["centered"] is not None
            and x["screen"]["centered"] > 1e-6
        ]
        winner = max(candidates, key=lambda x: x["screen"]["centered"], default=None)
        images.append(
            dict(
                i=i,
                first=first["uid"],
                last=last["uid"],
                pick=winner["uid"] if winner else None,
                zone=winner["zone"] if winner else None,
            )
        )
    index = {x["uid"]: x for x in reports}
    compare = {}
    for name in ("first", "last"):
        pairs = [(index[x["pick"]]["holdout"], index[x[name]]["holdout"]) for x in images if x["pick"]]
        good = [(a, b) for a, b in pairs if a["centered"] is not None and b["centered"] is not None]
        compare[name] = dict(
            paired=len(good),
            total_picked=len(pairs),
            centered_delta=bootstrap([a["centered"] - b["centered"] for a, b in good]),
            raw_delta=bootstrap([a["raw"] - b["raw"] for a, b in good]),
            validity_delta_all_picks=bootstrap([a["valid_rate"] - b["valid_rate"] for a, b in pairs]),
        )
    summary = dict(
        sites=len(picks),
        requests=len(records),
        images=len(images),
        screen_zones=Counter(x["zone"] or "none" for x in images),
        status=Counter(x["status"] for x in records),
        finish=Counter(x["finish"] for x in records),
        boundary_failures=sum(not x["boundary"] for x in records),
        holdout=compare,
    )
    return reports, images, summary


def main():
    from transformers import AutoTokenizer

    d = run_dir()
    meta, sources, sites = inputs()
    picks, records = read(d, "selected"), read(d, "continuations")
    assert picks == select(sites, read(d, "scores"))
    lookup = {x["uid"]: x for x in picks}
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    for (job, prefix), r in zip(jobs(picks, sources), records, strict=True):
        assert 0 < len(r["ids"]) <= job["budget"]
        assert r == outcome(
            tok, sources[job["i"]], lookup[job["uid"]], job, prefix, r["ids"], meta["actions"], r["finish"]
        )
    reports, images, summary = evaluate(picks, records)
    save(d, "metrics", reports)
    save(d, "winners", images)
    text = json.dumps(summary, indent=2, allow_nan=False)
    with (d / "summary.json").open("x") as f:
        print(text, file=f)
    print(text)


if __name__ == "__main__":
    main()
