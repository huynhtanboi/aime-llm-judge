"""Accuracy change by problem difficulty. Difficulty = the initial model's pass rate on that problem (n_correct/n in the
baseline per-problem CSV): easy >= 0.75, hard <= 0.25, medium in between.

    python rl/difficulty_split.py <baseline csv[+csv]> <run csv[+csv]> [...]

Per run and bucket: number of problems, baseline accuracy, run accuracy, difference. The user's GEPA observation
(hard-first curricula help hard problems and hurt easy ones) is the question this answers for RL.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from compare_evals import load  # noqa: E402

EASY, HARD = 0.75, 0.25


def bucket(p):
    return "easy" if p >= EASY else ("hard" if p <= HARD else "medium")


def acc(rows, ids):
    n = sum(int(rows[i]["n"]) for i in ids); ok = sum(int(rows[i]["n_correct"]) for i in ids)
    return ok / max(1, n)


def main():
    base = load(sys.argv[1])
    diff = {i: int(r["n_correct"]) / int(r["n"]) for i, r in base.items()}
    buckets = {b: sorted(i for i in base if bucket(diff[i]) == b) for b in ("easy", "medium", "hard")}
    print(f"{'run':40s} " + " ".join(f"{b:>22s}" for b in buckets) + "    (n problems: " +
          ", ".join(f"{b} {len(ids)}" for b, ids in buckets.items()) + ")")
    print(f"{'initial model':40s} " + " ".join(f"{acc(base, ids):22.3f}" for ids in buckets.values()))
    for path in sys.argv[2:]:
        run = load(path)
        name = os.path.basename(path.split("+")[0]).replace("louislzh-aime-", "").replace("__eval.csv", "")[:40]
        cells = []
        for b, ids in buckets.items():
            ids = [i for i in ids if i in run]
            a0, a1 = acc(base, ids), acc(run, ids)
            cells.append(f"{a1:.3f} ({a1 - a0:+.3f})")
        print(f"{name:40s} " + " ".join(f"{c:>22s}" for c in cells))


if __name__ == "__main__":
    main()
