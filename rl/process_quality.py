"""Process quality of judged evaluation outputs: C0 rate among correct rollouts, error types, first-error position.

    python rl/process_quality.py [--judge=kimi-k2.6] base c-s0-ep1 a-s0 b-s0 ...   (rl/data/labels/eval/<name>__<judge>.jsonl)

Per model: judged correct rollouts, C0 rate (process also correct) with a 95% bootstrap CI over problems, the
difference to the first model (paired bootstrap over problems), error-type shares among non-C0 rollouts, and the
mean relative position of the first error (start_step / num_steps).
"""
import collections
import glob
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


JUDGE = "*"


def load(name):
    paths = glob.glob(os.path.join(HERE, "data", "labels", "eval", f"{name}__{JUDGE}.jsonl"))
    if not paths:
        raise SystemExit(f"no label file for {name}")
    rows = [json.loads(l) for p in paths for l in open(p) if l.strip()]
    return [r for r in rows if not r.get("judge_error")]


def per_problem(rows):
    d = collections.defaultdict(lambda: [0, 0])
    for r in rows:
        d[(r.get("task"), r["id"])][0] += r["process_ok"]
        d[(r.get("task"), r["id"])][1] += 1
    return d


def c0_rate(rows):
    return sum(r["process_ok"] for r in rows) / max(1, len(rows))


def boot(d, iters=5000, seed=0, base=None):
    """Bootstrap over problems of the pooled C0 rate (or of its difference to `base`, paired by problem)."""
    keys = sorted(d) if base is None else sorted(set(d) & set(base))
    rng = random.Random(seed)
    vals = []
    for _ in range(iters):
        ks = [rng.choice(keys) for _ in keys]
        v = sum(d[k][0] for k in ks) / max(1, sum(d[k][1] for k in ks))
        if base is not None:
            v -= sum(base[k][0] for k in ks) / max(1, sum(base[k][1] for k in ks))
        vals.append(v)
    vals.sort()
    return vals[int(0.025 * iters)], vals[int(0.975 * iters)]


def main():
    global JUDGE
    names = sys.argv[1:]
    if names and names[0].startswith("--judge="):      # e.g. --judge=kimi-k2.6 or --judge=gpt-5.6-luna
        JUDGE = names.pop(0).split("=", 1)[1]
    ref = None
    print(f"{'model':14s} {'judged':>6s} {'C0 rate':>8s} {'95% CI':>16s} {'diff vs first':>22s}  "
          f"{'E1':>5s} {'E2':>5s} {'E3':>5s} {'E4':>5s} {'E5':>5s} {'E6':>5s} {'NOVEL':>5s}  first-err pos")
    for name in names:
        rows = load(name)
        d = per_problem(rows)
        lo, hi = boot(d)
        if ref is None:
            ref = d
            diff = "(reference)"
        else:
            m = c0_rate(rows) - sum(v[0] for v in ref.values()) / sum(v[1] for v in ref.values())
            dlo, dhi = boot(d, base=ref)
            diff = f"{m:+.3f} [{dlo:+.3f}, {dhi:+.3f}]"
        bad = [r for r in rows if not r["process_ok"]]
        types = collections.Counter(t for r in bad for t in sorted({e["type"] for e in r["errors"]}))
        n_bad = max(1, len(bad))
        pos = [min(e["start_step"] for e in r["errors"]) / r["num_steps"] for r in bad
               if r.get("num_steps") and r["errors"] and all(isinstance(e.get("start_step"), int) for e in r["errors"])]
        shares = " ".join(f"{types[t] / n_bad:5.2f}" for t in ("E1", "E2", "E3", "E4", "E5", "E6", "NOVEL"))
        print(f"{name:14s} {len(rows):6d} {c0_rate(rows):8.3f} [{lo:.3f}, {hi:.3f}] {diff:>22s}  {shares}  "
              f"{(sum(pos) / len(pos)) if pos else float('nan'):.2f}")


if __name__ == "__main__":
    main()
