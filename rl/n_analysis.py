"""PLAN_N 2.2 / 2.4 / 14 analysis for the N-series: per-problem answer accuracy A and joint accuracy J (answer correct AND
process valid) from per-problem result CSVs (rl/results/<stem>__<task>.csv) plus judge label files
(rl/data/labels/eval/<name>__<judge>.jsonl), paired comparisons between conditions with a bootstrap over problems AND
seeds, and the unknown-label bounds.

    python rl/n_analysis.py --judge gpt-5.6-luna --task dev \
        O=n02-o-s0-lr1kl0-step144,n02-o-s1-lr1kl0-step144,n02-o-s2-lr1kl0-step144 \
        H=n02-h-s0-step144,n02-h-s1-step144,n02-h-s2-step144 \
        Hpi=... --compare H-O H-Hpi [--boot 10000] [--holm]

A condition = comma-separated run names, one per seed, in seed order (seed pairing across conditions is positional).
Run name <name> must have rl/results/louislzh-aime-op-<name>__eval32__step<k>__<task>.csv -- pass the full stem instead
when it does not follow that pattern -- and labels rl/data/labels/eval/<name>__<judge>.jsonl (append @<labelname> when
the label file is named differently, e.g. the legacy j-cpen-nb stem whose labels are j-cpen-mt-step144).

Per problem q (n rollouts, c correct, m judged among the correct, v valid, u judged-but-unknown):
    A_q = c/n,  J_q = (c/n) * v/(m-u)   (unknown excluded from the share; c>0 and m-u=0 -> the condition's global share, flagged)
    bounds: J_q^low = (c/n) * v/m,  J_q^high = (c/n) * (v+u)/m
Report per condition: A, J (mean over problems, then over seeds), S = A - J, P = J/A, judged / unknown counts, bounds.
Comparisons: for X-Y, per seed s the paired per-problem difference d_q = J_q^X(s) - J_q^Y(s); point estimate = mean over
problems and seeds; bootstrap (default 10,000) resamples problems with the same indices for every condition and seed, and
resamples seeds (with replacement, keeping the condition pairing); 95% percentile interval; also the per-seed means and
the leave-one-seed-out means (PLAN_N 14.2). --holm applies Holm's step-down to the bootstrap p-values of the listed
comparisons (two-sided, p = 2*min(P(d<=0), P(d>=0)) under the bootstrap distribution shifted to the null).
"""
import argparse
import collections
import csv
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "results")


def stem_of(name, task):
    if name.startswith("louislzh-"):
        return f"{R}/{name}__{task}.csv"
    run, _, step = name.rpartition("-step")
    return f"{R}/louislzh-aime-op-{run}__eval32__step{step}__{task}.csv"


def label_name(name):
    """louislzh-aime-op-<run>__eval32__step<k> -> <run>-step<k> (the label files use the short name)."""
    if "__eval32__step" in name:
        run, _, step = name.partition("__eval32__step")
        return run.replace("louislzh-aime-op-", "") + "-step" + step.split("__")[0]
    return name


def load_condition(name, task, judge):
    name, _, lab_override = name.partition("@")          # run@labelname when the label file has another name
    rows = {}
    with open(stem_of(name, task)) as f:
        for r in csv.DictReader(f):
            rows[r["id"]] = (int(r["n"]), int(r["n_correct"]))
    lab = collections.defaultdict(lambda: [0, 0, 0])      # pid -> [judged, valid, unknown]
    path = os.path.join(HERE, "data", "labels", "eval", f"{lab_override or label_name(name)}__{judge}.jsonl")
    if os.path.exists(path):
        for line in open(path):
            r = json.loads(line)
            if r.get("task", task) != task:
                continue
            x = lab[r["id"]]; x[0] += 1
            if r.get("judge_error") or r.get("process_ok") is None:
                x[2] += 1
            elif r["process_ok"]:
                x[1] += 1
    else:
        print(f"warning: no labels {path}; J uses A (process assumed valid)", file=sys.stderr)
    tot_v = sum(v[1] for v in lab.values()); tot_m = sum(v[0] - v[2] for v in lab.values())
    g_share = tot_v / tot_m if tot_m else 1.0
    out, flagged = {}, 0
    for pid, (n, c) in rows.items():
        A = c / n
        m, v, u = lab.get(pid, [0, 0, 0])
        if c == 0:
            out[pid] = (A, 0.0, 0.0, 0.0, m, u); continue
        if m - u > 0:
            share = v / (m - u)
        else:
            share = g_share; flagged += 1
        low = A * (v / m) if m else A * share
        high = A * ((v + u) / m) if m else A * share
        out[pid] = (A, A * share, low, high, m, u)
    return out, flagged


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("conds", nargs="+", help="NAME=run1,run2,...")
    ap.add_argument("--judge", default="gpt-5.6-luna")
    ap.add_argument("--task", default="dev")
    ap.add_argument("--compare", nargs="*", default=[], help="pairs X-Y")
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--holm", action="store_true")
    args = ap.parse_args()

    conds = {}
    for spec in args.conds:
        name, runs = spec.split("=", 1)
        conds[name] = [load_condition(r, args.task, args.judge) for r in runs.split(",")]
    pids = sorted(set.intersection(*(set(d.keys()) for c in conds.values() for d, _ in c)))
    n_seeds = {k: len(v) for k, v in conds.items()}
    print(f"judge {args.judge}, task {args.task}, {len(pids)} problems, seeds per condition {n_seeds}")
    print(f"{'condition':10s} {'A':>6s} {'J':>6s} {'S=A-J':>6s} {'P=J/A':>6s}  {'J low':>6s} {'J high':>6s}  judged/unknown  per-seed J")
    for name, seeds in conds.items():
        A = [mean(d[p][0] for p in pids) for d, _ in seeds]
        J = [mean(d[p][1] for p in pids) for d, _ in seeds]
        lo = [mean(d[p][2] for p in pids) for d, _ in seeds]
        hi = [mean(d[p][3] for p in pids) for d, _ in seeds]
        m = sum(d[p][4] for d, _ in seeds for p in pids); u = sum(d[p][5] for d, _ in seeds for p in pids)
        fl = sum(f for _, f in seeds)
        print(f"{name:10s} {mean(A):6.3f} {mean(J):6.3f} {mean(A) - mean(J):6.3f} {mean(J) / max(1e-9, mean(A)):6.3f}  "
              f"{mean(lo):6.3f} {mean(hi):6.3f}  {m}/{u}{' (' + str(fl) + ' problems fell back to the global share)' if fl else ''}  "
              + " ".join(f"{j:.3f}" for j in J))

    rng = random.Random(args.seed)
    results = []
    for pair in args.compare:
        x, y = pair.split("-", 1)
        sx, sy = conds[x], conds[y]
        S = min(len(sx), len(sy))
        for metric, idx in (("J", 1), ("A", 0)):
            D = [[sx[s][0][p][idx] - sy[s][0][p][idx] for p in pids] for s in range(S)]   # seeds x problems
            point = mean(mean(d) for d in D)
            per_seed = [mean(d) for d in D]
            loo = [mean(mean(D[t]) for t in range(S) if t != s) for s in range(S)] if S > 1 else []
            boots = []
            for _ in range(args.boot):
                ps = [rng.randrange(len(pids)) for _ in pids]
                ss = [rng.randrange(S) for _ in range(S)]
                boots.append(mean(mean(D[s][p] for p in ps) for s in ss))
            boots.sort()
            lo, hi = boots[int(0.025 * len(boots))], boots[int(0.975 * len(boots)) - 1]
            centred = [b - point for b in boots]                     # null distribution
            p_le = sum(1 for b in centred if b <= -abs(point)) / len(boots)
            p_ge = sum(1 for b in centred if b >= abs(point)) / len(boots)
            pval = min(1.0, p_le + p_ge)
            results.append((pair, metric, point, lo, hi, per_seed, loo, pval))
    if results:
        print(f"\ncomparisons (paired by problem and seed; bootstrap {args.boot} over problems and seeds)")
        for pair, metric, point, lo, hi, per_seed, loo, pval in results:
            print(f"  d{metric}({pair}) = {point:+.4f}  [{lo:+.4f}, {hi:+.4f}]  p {pval:.3f}  per seed "
                  + " ".join(f"{v:+.3f}" for v in per_seed) + ("  leave-one-seed-out " + " ".join(f"{v:+.3f}" for v in loo) if loo else ""))
        if args.holm:
            prim = [r for r in results if r[1] == "J"]
            order = sorted(range(len(prim)), key=lambda i: prim[i][7])
            m = len(prim); adj = [0.0] * m; running = 0.0
            for rank, i in enumerate(order):
                running = max(running, min(1.0, (m - rank) * prim[i][7])); adj[i] = running
            print("  Holm-adjusted p (dJ comparisons): " + ", ".join(f"{prim[i][0]} {adj[i]:.3f}" for i in range(m)))


if __name__ == "__main__":
    main()
