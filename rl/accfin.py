"""Accuracy among finished (non-truncated) rollouts vs. the base model, paired bootstrap over problems.

    python rl/accfin.py <base prefix> <run prefix> [<run prefix> ...]      (prefixes under rl/results/, without __eval*.csv)
    python rl/accfin.py base cx48=louislzh-aime-tr-cx48-s0,louislzh-aime-tr-cx48-s1   (name=comma list pools the runs)
"""
import csv
import os
import random
import sys

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def load(prefix):
    rows = {}
    for t in ("eval", "eval18"):
        p = os.path.join(R, f"{prefix}__{t}.csv")
        if os.path.exists(p):
            with open(p) as f:
                rows.update({r["id"]: {k: int(r[k]) for k in ("n", "n_correct", "n_truncated")} for r in csv.DictReader(f)})
    if not rows:
        raise SystemExit(f"no csv for {prefix}")
    return rows


def pooled(prefixes):
    pool = {}
    for p in prefixes:
        for i, row in load(p).items():
            q = pool.setdefault(i, {"n": 0, "n_correct": 0, "n_truncated": 0})
            for k in q:
                q[k] += row[k]
    return pool


def accfin(rows, ids):
    ok = sum(rows[i]["n_correct"] for i in ids)
    fin = sum(rows[i]["n"] - rows[i]["n_truncated"] for i in ids)
    return ok / fin


def diff(a, b, iters=10000, seed=0):
    ids = sorted(set(a) & set(b))
    rng = random.Random(seed)
    out = sorted(accfin(a, ks) - accfin(b, ks) for ks in ([rng.choice(ids) for _ in ids] for _ in range(iters)))
    return accfin(a, ids) - accfin(b, ids), out[int(0.025 * iters)], out[int(0.975 * iters)]


def main():
    base = load(sys.argv[1]) if "=" not in sys.argv[1] else pooled(sys.argv[1].split("=")[1].split(","))
    print(f"{'run':40s} {'acc|finished':>12s}   diff vs base [95% CI]")
    ids = sorted(base)
    print(f"{sys.argv[1][:40]:40s} {accfin(base, ids):12.3f}   (baseline)")
    for arg in sys.argv[2:]:
        name, spec = (arg.split("=", 1) if "=" in arg else (arg, arg))
        rows = pooled(spec.split(","))
        m, lo, hi = diff(rows, base)
        print(f"{name[:40]:40s} {accfin(rows, sorted(rows)):12.3f}   {m:+.3f} [{lo:+.3f}, {hi:+.3f}]")


if __name__ == "__main__":
    main()
