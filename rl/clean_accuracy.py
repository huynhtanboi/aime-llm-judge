"""Clean-correct rate ("真对率"): share of ALL solutions whose answer is correct and whose reasoning the judge found error-free.

    python rl/clean_accuracy.py [--judge=kimi-k2.6] base16k=louislzh-aime-ro-q9b-ev32-16k j-clean-mt-step96=louislzh-aime-op-j-clean-mt__eval32__step96 ...

Each argument is <label name>=<result stem>: labels from rl/data/labels/eval/<label name>__kimi-k2.6.jsonl (8 judged correct
solutions per problem), per-problem answer counts from rl/results/<stem>__eval.csv and __eval18.csv (32 per problem).
Per problem: clean rate = n_correct/n * (judged process_ok share among that problem's usable judged rows); averaged over the
180 problems. Problems whose judged rows all failed fall back to the model's global clean share. Also prints the accuracy and
the flawed-correct rate (correct but process error) = accuracy - clean rate, with a paired bootstrap over problems against
the first model.
"""
import collections
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from compare_evals import load  # noqa: E402

R = os.path.join(HERE, "results")


JUDGE = "kimi-k2.6"


def per_problem(label, stem, judge=None):
    rows = load(f"{R}/{stem}__eval.csv+{R}/{stem}__eval18.csv")
    path = os.path.join(HERE, "data", "labels", "eval", f"{label}__{judge or JUDGE}.jsonl")
    ok = collections.defaultdict(lambda: [0, 0])
    for line in open(path):
        r = json.loads(line)
        if r.get("judge_error"):
            continue
        k = (r["task"], r["id"])
        ok[k][0] += bool(r["process_ok"]); ok[k][1] += 1
    g_ok = sum(v[0] for v in ok.values()) / max(1, sum(v[1] for v in ok.values()))
    out = {}
    for pid, r in rows.items():            # problem ids are unique across the two tasks (year ranges do not overlap)
        n, nc = int(r["n"]), int(r["n_correct"])
        acc = nc / n
        c = ok.get(("eval", pid)) or ok.get(("eval18", pid))
        share = c[0] / c[1] if c and c[1] else g_ok
        out[pid] = (acc, acc * share if nc else 0.0)
    return out


def main():
    global JUDGE
    args = sys.argv[1:]
    if args and args[0].startswith("--judge="):
        JUDGE = args[0].split("=", 1)[1]; args = args[1:]
    specs = [a.split("=", 1) for a in args]
    data = [(label, per_problem(label, stem)) for label, stem in specs]
    keys = sorted(data[0][1])
    rng = random.Random(0)
    boots = [[rng.choice(keys) for _ in keys] for _ in range(1000)]
    ref = data[0][1]
    print(f"{'model':24s} {'acc':>6s} {'clean':>6s} {'flawed':>6s}   clean diff vs first [95% CI]")
    for label, d in data:
        acc = sum(d[k][0] for k in keys) / len(keys)
        clean = sum(d[k][1] for k in keys) / len(keys)
        diffs = sorted(sum(d[k][1] - ref[k][1] for k in b) / len(b) for b in boots)
        lo, hi = diffs[25], diffs[974]
        print(f"{label:24s} {acc:6.3f} {clean:6.3f} {acc - clean:6.3f}   {clean - sum(ref[k][1] for k in keys) / len(keys):+.3f} [{lo:+.3f}, {hi:+.3f}]")


if __name__ == "__main__":
    main()
