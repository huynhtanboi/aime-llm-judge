"""Pairwise agreement of judges on the same solutions (PLAN_N N01 preparation: which judge can replace Kimi-thinking as
the training judge, and how far the judges disagree before any human label exists).

    python rl/judge_compare.py base16k j-answer-s0-step144 j-cpen-mt-step144 --judges kimi-k2.6 kimi-k2.6-nothink gpt-5.6-luna

Reads rl/data/labels/eval/<name>__<judge>.jsonl, keeps the (id, sample_idx, task) keys every listed judge labelled
without error, and prints per name: each judge's clean (C0) share, pairwise agreement / Cohen's kappa / P(clean | other
says clean) / P(clean | other says error), first-error-type agreement on solutions both call flawed, and per-judge
output tokens. Then the ranking check: does each judge order the names the same way by clean share (the sections 7-9
finding clean_pen > control must survive the judge switch).
"""
import argparse
import collections
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))


def load(name, judge):
    path = os.path.join(HERE, "data", "labels", "eval", f"{name}__{judge}.jsonl")
    if not os.path.exists(path):
        return None
    out = {}
    for line in open(path):
        r = json.loads(line)
        if r.get("judge_error"):
            continue
        out[(r["id"], r["sample_idx"], r.get("task", "eval"))] = r
    return out


def first_error(r):
    errs = r.get("errors") or []
    if r["process_ok"] or not errs:
        return "C0"
    return min(errs, key=lambda e: (e.get("start_step") if isinstance(e.get("start_step"), int) else 10 ** 9))["type"]


def kappa(a, b):
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return (po - pe) / (1 - pe) if pe < 1 else float("nan"), po


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="+")
    ap.add_argument("--judges", nargs="+", default=["kimi-k2.6", "kimi-k2.6-nothink", "gpt-5.6-luna"])
    args = ap.parse_args()
    shares = collections.defaultdict(dict)
    for name in args.names:
        labs = {j: load(name, j) for j in args.judges}
        have = [j for j in args.judges if labs[j]]
        if len(have) < 2:
            print(f"{name}: labels for {have} only; skipped"); continue
        keys = set.intersection(*(set(labs[j]) for j in have))
        print(f"\n== {name}: {len(keys)} solutions labelled by all of {have}")
        for j in have:
            rows = [labs[j][k] for k in keys]
            c0 = sum(r["process_ok"] for r in rows) / len(rows)
            shares[j][name] = c0
            toks = [r.get("completion_tokens") for r in rows if r.get("completion_tokens")]
            print(f"  {j:18s} clean share {c0:.3f}   mean judge output tokens {sum(toks) / max(1, len(toks)):.0f}")
        for i in range(len(have)):
            for k2 in range(i + 1, len(have)):
                a_j, b_j = have[i], have[k2]
                a = [int(labs[a_j][k]["process_ok"]) for k in sorted(keys)]
                b = [int(labs[b_j][k]["process_ok"]) for k in sorted(keys)]
                kap, agree = kappa(a, b)
                p_c_given_c = sum(x and y for x, y in zip(a, b)) / max(1, sum(b))
                p_c_given_e = sum(x and not y for x, y in zip(a, b)) / max(1, len(b) - sum(b))
                both_err = [k for k in sorted(keys) if not labs[a_j][k]["process_ok"] and not labs[b_j][k]["process_ok"]]
                same_type = sum(first_error(labs[a_j][k]) == first_error(labs[b_j][k]) for k in both_err)
                print(f"  {a_j} vs {b_j}: agreement {agree:.3f}  kappa {kap:.3f}  "
                      f"P({a_j} clean | {b_j} clean) {p_c_given_c:.2f}  P({a_j} clean | {b_j} error) {p_c_given_e:.2f}  "
                      f"first-error type agreement on {len(both_err)} both-flawed: {same_type / max(1, len(both_err)):.2f}")
    if len(args.names) > 1:
        print("\n== clean share by name (ranking check)")
        for j, d in shares.items():
            order = sorted(d, key=d.get)
            print(f"  {j:18s} " + "  ".join(f"{n} {d[n]:.3f}" for n in args.names if n in d) + f"   order: {' < '.join(order)}")


if __name__ == "__main__":
    main()
