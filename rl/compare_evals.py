"""Compare evaluation runs on the same problems against a baseline (per-problem CSVs from summarize_rollouts.py).

    python rl/compare_evals.py rl/results/louislzh-aime-ro-q9b-v1__eval.csv \
        rl/results/louislzh-aime-tr-c-q9b-v1__ckpt_epoch*__eval.csv

Per run: accuracy (mean over all rollouts), pass@G, truncation rate, accuracy among rollouts that finished, mean
response tokens, and the accuracy difference to the baseline with a 95% paired bootstrap CI over problems.
"""
import csv
import random
import sys


def load(path):
    """One per-problem CSV, or several joined with '+' (e.g. the 2024-2026 and 2018-2020 tables of one run)."""
    rows = {}
    for p in path.split("+"):
        with open(p) as f:
            rows.update({r["id"]: r for r in csv.DictReader(f)})
    return rows


def stats(rows):
    n = sum(int(r["n"]) for r in rows.values())
    ok = sum(int(r["n_correct"]) for r in rows.values())
    tr = sum(int(r["n_truncated"]) for r in rows.values())
    return {"acc": ok / n, "pass": sum(int(r["n_correct"]) > 0 for r in rows.values()) / len(rows),
            "trunc": tr / n, "acc_finished": ok / max(1, n - tr),
            "tokens": sum(float(r["mean_tokens"]) * int(r["n"]) for r in rows.values()) / n}


def paired_ci(base, run, iters=10000, seed=0):
    ids = sorted(set(base) & set(run))
    d = [int(run[i]["n_correct"]) / int(run[i]["n"]) - int(base[i]["n_correct"]) / int(base[i]["n"]) for i in ids]
    rng = random.Random(seed)
    boots = sorted(sum(rng.choice(d) for _ in d) / len(d) for _ in range(iters))
    return sum(d) / len(d), boots[int(0.025 * iters)], boots[int(0.975 * iters)], len(ids)


def main():
    base_path, runs = sys.argv[1], sys.argv[2:]
    base = load(base_path)
    g = int(next(iter(base.values()))["n"])
    print(f"{'run':58s} {'acc':>6s} {'pass@' + str(g):>8s} {'trunc':>6s} {'acc|fin':>7s} {'tokens':>7s}   diff vs base [95% CI]")
    b = stats(base)
    print(f"{base_path.split('/')[-1][:58]:58s} {b['acc']:6.3f} {b['pass']:8.3f} {b['trunc']:6.3f} {b['acc_finished']:7.3f} {b['tokens']:7.0f}   (baseline, {len(base)} problems)")
    for path in runs:
        run = load(path)
        s = stats(run)
        m, lo, hi, n = paired_ci(base, run)
        print(f"{path.split('/')[-1].split('+')[0][:58]:58s} {s['acc']:6.3f} {s['pass']:8.3f} {s['trunc']:6.3f} {s['acc_finished']:7.3f} {s['tokens']:7.0f}   {m:+.3f} [{lo:+.3f}, {hi:+.3f}] (n={n})")


if __name__ == "__main__":
    main()
