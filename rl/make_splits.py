"""PLAN_N 3.1 data freeze: split the 812-problem training pool (rl/data/train_pool.jsonl) into train_v1 (716) and dev_v1
(96) by problem family, check near-duplicates inside the pool and against the two legacy evaluation sets, and write a
manifest with hashes.

    python3 rl/make_splits.py            -> rl/data/splits/{train_v1,dev_v1,legacy_eval_v1}.jsonl, split_manifest_v1.json

Problem family: AIME problems are identified by year-contest-number; the pool has one text version per problem. Two
problems whose normalised texts share >= 0.6 of their word 5-grams are put in the same family (and listed in the manifest
for a human look), so a family never straddles train / dev / legacy_eval. dev is a stratified (by year) random sample of
families with seed 20261202. Nothing here looks at any model output, so the split is fixed before any result exists.
"""
import collections
import hashlib
import json
import os
import random
import re

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SEED = 20261202
N_DEV = 96
VERSION = "v1"


def load(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def norm(text):
    t = text.lower()
    t = re.sub(r"\$", " ", t)
    t = re.sub(r"\\[a-z]+", " ", t)               # latex commands
    t = re.sub(r"[^a-z0-9]+", " ", t)
    return t.split()


def shingles(words, n=5):
    return {" ".join(words[i:i + n]) for i in range(max(0, len(words) - n + 1))} or {" ".join(words)}


def jaccard(a, b):
    return len(a & b) / max(1, len(a | b))


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def main():
    pool = load(os.path.join(HERE, "data", "train_pool.jsonl"))
    legacy = (load(os.path.join(ROOT, "data", "problems", "aime_2024_2026.jsonl"))
              + load(os.path.join(ROOT, "data", "problems", "aime_2018_2020.jsonl")))
    for r in legacy:
        r.setdefault("year", int(r["id"][:4]))
    allp = [dict(r, pool="train_pool") for r in pool] + [dict(r, pool="legacy_eval") for r in legacy]
    ids = [r["id"] for r in allp]
    assert len(ids) == len(set(ids)), "duplicate ids"

    # near-duplicate families (union-find over pairs above the threshold)
    sh = {r["id"]: shingles(norm(r["problem"])) for r in allp}
    parent = {i: i for i in ids}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x

    pairs = []
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            s = jaccard(sh[ids[i]], sh[ids[j]])
            if s >= 0.6:
                pairs.append((ids[i], ids[j], round(s, 3)))
                parent[find(ids[i])] = find(ids[j])
    fam = {i: find(i) for i in ids}
    families = collections.defaultdict(list)
    for i in ids:
        families[fam[i]].append(i)
    cross = [sorted(m) for m in families.values() if len({next(r for r in allp if r["id"] == x)["pool"] for x in m}) > 1]

    # dev: stratified by year over train-pool families (a family is one unit)
    pool_fams = sorted({fam[r["id"]] for r in pool})
    fam_year = {f: min(int(next(r for r in allp if r["id"] == x)["year"]) for x in families[f]) for f in pool_fams}
    rng = random.Random(SEED)
    by_year = collections.defaultdict(list)
    for f in pool_fams:
        by_year[fam_year[f]].append(f)
    # proportional allocation with largest remainders, then random families within year
    n_total = len(pool_fams)
    quota = {y: N_DEV * len(fs) / n_total for y, fs in by_year.items()}
    base = {y: int(q) for y, q in quota.items()}
    rest = N_DEV - sum(base.values())
    for y in sorted(quota, key=lambda y: -(quota[y] - base[y]))[:rest]:
        base[y] += 1
    dev_fams = set()
    for y, fs in sorted(by_year.items()):
        fs = sorted(fs); rng.shuffle(fs)
        dev_fams.update(fs[:base[y]])
    dev = [r for r in pool if fam[r["id"]] in dev_fams]
    train = [r for r in pool if fam[r["id"]] not in dev_fams]
    assert len(dev) + len(train) == len(pool)

    out = os.path.join(HERE, "data", "splits"); os.makedirs(out, exist_ok=True)
    files = {}
    for name, rows in ((f"train_{VERSION}", train), (f"dev_{VERSION}", dev), (f"legacy_eval_{VERSION}", legacy)):
        path = os.path.join(out, name + ".jsonl")
        with open(path, "w") as f:
            for r in sorted(rows, key=lambda r: r["id"]):
                rec = {k: r[k] for k in ("id", "year", "problem", "answer") if k in r}
                rec["problem_family_id"] = fam[r["id"]]
                rec["split"] = name
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        files[name] = {"path": os.path.relpath(path, ROOT), "n": len(rows), "sha256": sha(path)}
    manifest = {
        "version": VERSION, "seed": SEED, "created": __import__("time").strftime("%Y-%m-%dT%H:%M:%SZ", __import__("time").gmtime()),
        "creator": "louislzh (rl/make_splits.py)",
        "source_pool": {"path": "rl/data/train_pool.jsonl", "n": len(pool), "sha256": sha(os.path.join(HERE, "data", "train_pool.jsonl"))},
        "legacy_eval_sources": ["data/problems/aime_2024_2026.jsonl", "data/problems/aime_2018_2020.jsonl"],
        "files": files,
        "dev_per_year": {str(y): sum(1 for r in dev if int(r["year"]) == y) for y in sorted(by_year)},
        "near_duplicate_threshold": "word 5-gram Jaccard >= 0.6 on normalised text",
        "near_duplicate_pairs": pairs,
        "families_with_more_than_one_problem": [sorted(m) for m in families.values() if len(m) > 1],
        "families_crossing_pools": cross,
        "notes": ["train/dev are the only pools used for training and configuration choices in the N-series",
                  "legacy_eval = the 180 held-out AIME problems (2018-2020, 2024-2026) used by sections 6-9; descriptive bridge only",
                  "confirm_test is NOT built here: it must come from a non-AIME source (all AIME years are in these pools)"],
    }
    with open(os.path.join(out, f"split_manifest_{VERSION}.json"), "w") as f:
        json.dump(manifest, f, indent=1, ensure_ascii=False)
    print(json.dumps({k: v for k, v in manifest.items() if k not in ("near_duplicate_pairs", "families_with_more_than_one_problem")}, indent=1, ensure_ascii=False))
    print("near-duplicate pairs:", len(pairs), pairs[:20])


if __name__ == "__main__":
    main()
