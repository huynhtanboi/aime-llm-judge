"""Summarize a rollout run (devdsk; reads the shards straight from S3, keeps only small tables locally).

    python rl/summarize_rollouts.py louislzh-aime-ro-smoke
    python rl/summarize_rollouts.py s3://.../rollouts/NAME   |   /local/dir/with/<task>/shard_*.jsonl.gz

Per task: accuracy (mean over all rollouts), pass@G, truncation rate, response length, and the number of problems
whose group has both correct and wrong rollouts (only those give a non-zero GRPO advantage under setting C).
Writes rl/results/<run>__<task>.csv with one row per problem.
"""
import csv
import glob
import gzip
import io
import json
import os
import subprocess
import sys

EGRESS = "s3://obsidian-egress-prod-us-east-1/dataprep-output/louislzh/aime/rollouts"
HERE = os.path.dirname(os.path.abspath(__file__))


def iter_shards(root):
    """Yield (task, record) from a local dir or an s3 prefix."""
    if root.startswith("s3://"):
        ls = subprocess.run(["aws", "s3", "ls", "--recursive", root.rstrip("/") + "/"], capture_output=True,
                            text=True, check=True).stdout.split("\n")
        bucket = root.split("/")[2]
        keys = sorted(line.split()[-1] for line in ls if line.strip().endswith(".jsonl.gz"))
        for key in keys:
            task = key.split("/")[-2]
            data = subprocess.run(["aws", "s3", "cp", f"s3://{bucket}/{key}", "-"], capture_output=True,
                                  check=True).stdout
            with gzip.open(io.BytesIO(data), "rt") as f:
                for line in f:
                    yield task, json.loads(line)
    else:
        for path in sorted(glob.glob(os.path.join(root, "*", "shard_*.jsonl.gz"))):
            with gzip.open(path, "rt") as f:
                for line in f:
                    yield os.path.basename(os.path.dirname(path)), json.loads(line)


def main():
    arg = sys.argv[1]
    root = arg if (arg.startswith("s3://") or os.path.isdir(arg)) else f"{EGRESS}/{arg}"
    run = root.rstrip("/").split("/")[-1]
    parts = root.rstrip("/").split("/")
    if "train" in parts and len(parts) >= parts.index("train") + 4:   # .../train/<job>/<tag>/<ckpt>
        job, tag, ckpt = parts[parts.index("train") + 1:parts.index("train") + 4]
        run = f"{job}__{ckpt}" if tag == "eval" else f"{job}__{tag}__{ckpt}"
    per_task = {}
    for task, rec in iter_shards(root):
        s = rec["samples"]
        per_task.setdefault(task, []).append({
            "id": rec["id"], "gt": rec["gt"], "n": len(s), "n_correct": sum(x["answer_ok"] for x in s),
            "n_truncated": sum(x["finish_reason"] == "length" for x in s),
            "mean_tokens": round(sum(x["n_tokens"] for x in s) / max(1, len(s)), 1),
            "preds": " ".join(str(x["pred"]) for x in s)})
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    for task, rows in sorted(per_task.items()):
        rows.sort(key=lambda r: r["id"])
        n = sum(r["n"] for r in rows)
        acc = sum(r["n_correct"] for r in rows) / n
        g = rows[0]["n"]
        mixed = sum(0 < r["n_correct"] < r["n"] for r in rows)
        all_right = sum(r["n_correct"] == r["n"] for r in rows)
        all_wrong = sum(r["n_correct"] == 0 for r in rows)
        trunc = sum(r["n_truncated"] for r in rows) / n
        mean_tok = sum(r["mean_tokens"] * r["n"] for r in rows) / n
        print(f"[{run} / {task}] {len(rows)} problems x {g}: accuracy {acc:.3f}, pass@{g} "
              f"{(len(rows) - all_wrong) / len(rows):.3f}, truncated {trunc:.3f}, mean tokens {mean_tok:.0f}; "
              f"groups mixed {mixed} / all correct {all_right} / all wrong {all_wrong}")
        out = os.path.join(HERE, "results", f"{run}__{task}.csv")
        with open(out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"  per-problem table: {os.path.relpath(out)}")


if __name__ == "__main__":
    main()
