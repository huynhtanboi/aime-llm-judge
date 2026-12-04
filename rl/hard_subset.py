"""PLAN_N 9.3: per-problem base accuracy p0 from the base model's calibration rollouts (64 per problem, train_v1) and the
frozen difficulty buckets.

    python rl/hard_subset.py s3://obsidian-egress-prod-us-east-1/dataprep-output/louislzh/aime/rollouts/louislzh-aime-n-calib-base

Buckets (frozen before any training result is read): zero = p0 == 0; hard = 0.02 <= p0 <= 0.20 (i.e. 1..13 of 64);
mixed = 0.20 < p0 < 0.95; easy = p0 >= 0.95. Writes rl/data/splits/train_v1_difficulty.jsonl (id, n, n_correct, p0,
n_truncated, bucket) and prints the bucket counts. The calibration rollouts are not training data.
"""
import collections
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from summarize_rollouts import iter_shards  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


def bucket(p0):
    if p0 == 0:
        return "zero"
    if p0 <= 0.20:
        return "hard"
    if p0 < 0.95:
        return "mixed"
    return "easy"


def main():
    root = sys.argv[1]
    out = {}
    for task, rec in iter_shards(root):
        n = len(rec["samples"]); c = sum(s["answer_ok"] for s in rec["samples"])
        tr = sum(s.get("finish_reason") == "length" for s in rec["samples"])
        out[rec["id"]] = {"id": rec["id"], "n": n, "n_correct": c, "p0": round(c / n, 4), "n_truncated": tr, "bucket": bucket(c / n),
                          "mean_tokens": round(sum(s.get("n_tokens", 0) for s in rec["samples"]) / n)}
    path = os.path.join(HERE, "data", "splits", "train_v1_difficulty.jsonl")
    with open(path, "w") as f:
        for pid in sorted(out):
            f.write(json.dumps(out[pid]) + "\n")
    cnt = collections.Counter(r["bucket"] for r in out.values())
    print(f"{len(out)} problems; buckets {dict(cnt)}; mean p0 {sum(r['p0'] for r in out.values()) / len(out):.3f}; "
          f"rollouts per problem {collections.Counter(r['n'] for r in out.values())}")
    print("written", path)


if __name__ == "__main__":
    main()
