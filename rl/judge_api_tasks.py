"""Re-judge existing judge task files (the exact solutions the on-cluster Kimi judge saw) with the API judge
(JUDGE_MODEL / OPENAI_API_BASE from .env, default gpt-5.6-luna), for a cross-judge check of process quality.

    set -a; source .env; set +a
    python rl/judge_api_tasks.py judge_eval16_base16k judge_eval16_j-cpen-mt-step96 ... [--workers 16] [--per-minute 100]

Task files are looked up under s3://agi-dataprep-us-east-1/louislzh/aime/judge_in/{,q5/,q10/,q11/} (cached in /tmp/xj).
Rows go to rl/data/labels/eval/<model>__<judge>.jsonl with the same fields as the Kimi labels, so rl/process_quality.py
--judge=<judge> and rl/clean_accuracy.py --judge <judge> read them directly. Resumable.
"""
import argparse
import gzip
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import litellm  # noqa: E402

from judge_buffer import JUDGE_NAME, LABEL_DIR, judge_items, read_labels  # noqa: E402

litellm.drop_params = True       # gpt-5.x rejects temperature=0 while reasoning; judge.py passes it
IN = "s3://agi-dataprep-us-east-1/louislzh/aime/judge_in"
CACHE = "/tmp/xj"


def fetch(task):
    os.makedirs(CACHE, exist_ok=True)
    local = os.path.join(CACHE, f"{task}.jsonl.gz")
    if not os.path.exists(local):
        for prefix in ("", "q11/", "q5/", "q10/", "q8/"):
            if subprocess.run(["aws", "s3", "cp", f"{IN}/{prefix}{task}.jsonl.gz", local, "--only-show-errors"],
                              capture_output=True).returncode == 0:
                break
        else:
            print(f"task file {task}.jsonl.gz not found under {IN} (expired credentials?); skipping", flush=True)
            return None
    with gzip.open(local, "rt") as f:
        return [json.loads(l) for l in f if l.strip()]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tasks", nargs="+")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--per-minute", type=int, default=100)
    ap.add_argument("--retry-failed", action="store_true")
    args = ap.parse_args()
    for task in args.tasks:
        rows = fetch(task)
        if not rows:
            continue
        name = rows[0]["key"]["model"]
        out_path = os.path.join(LABEL_DIR, "eval", f"{name}__{JUDGE_NAME}.jsonl")
        done = read_labels(out_path)
        problems = {}
        todo = []
        for r in rows:
            k = r["key"]
            problems[k["id"]] = {"problem": r["problem"], "answer": r["gt_answer"]}
            key = (k["id"], k["sample_idx"], k["task"])
            if key in done and not (args.retry_failed and done[key].get("judge_error")):
                continue
            todo.append((key, k["id"], r["solution"]))
        todo.sort()
        print(f"== {task} -> {name}: {len(rows)} rows, {len(done)} done, {len(todo)} to judge", flush=True)
        judge_items(todo, problems, out_path, args.workers, args.per_minute, extra=lambda k: {"task": k[2]})


if __name__ == "__main__":
    main()
