"""Judge the answer-correct rollouts of evaluation outputs (process quality of base / trained models).

    python rl/judge_eval.py NAME SOURCE [--per-problem 8] [--tasks eval eval18]
      NAME    label for the model, e.g. base, c-s0-ep1 (output rl/data/labels/eval/<NAME>__<judge>.jsonl)
      SOURCE  rollout run name (rollouts/<run>) or train/<job>/<tag>/<ckpt>, both under the egress prefix

For every evaluation problem the first --per-problem rollouts (by sample_idx) that are answer-correct are judged;
rows: {id, sample_idx, task, process_ok, num_steps, errors, judge_error}. Resumable like judge_buffer.py.
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
from judge_buffer import JUDGE_NAME, LABEL_DIR, judge_items, read_labels  # noqa: E402
from summarize_rollouts import EGRESS, iter_shards  # noqa: E402
import judge as J  # noqa: E402

EVAL_FILES = [os.path.join(os.path.dirname(HERE), "data", "problems", f) for f in ("aime_2024_2026.jsonl", "aime_2018_2020.jsonl")]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("name")
    ap.add_argument("source")
    ap.add_argument("--tasks", nargs="+", default=["eval", "eval18"])
    ap.add_argument("--per-problem", type=int, default=8, help="judge the first K correct rollouts of each problem")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--per-minute", type=int, default=50)
    ap.add_argument("--retry-failed", action="store_true")
    args = ap.parse_args()

    base = EGRESS.rsplit("/", 1)[0]          # .../aime
    if os.path.isdir(args.source):           # local copy (<dir>/<task>/shard_*.jsonl.gz); no S3 credentials needed
        root = args.source
    else:
        root = f"{EGRESS}/{args.source}" if "/" not in args.source else f"{base}/{args.source}"
    out_path = os.path.join(LABEL_DIR, "eval", f"{args.name}__{JUDGE_NAME}.jsonl")
    done = read_labels(out_path)
    problems = {pid: {"problem": p["problem"], "answer": int(p["answer"])} for pid, p in J.load_problems(EVAL_FILES).items()}
    todo, n_corr = [], 0
    for task, rec in iter_shards(root):
        if task not in args.tasks:
            continue
        kept = 0
        for s in sorted(rec["samples"], key=lambda s: s["sample_idx"]):
            if not s["answer_ok"]:
                continue
            n_corr += 1
            if kept >= args.per_problem:
                continue
            kept += 1
            key = (rec["id"], s["sample_idx"], task)
            if key in done and not (args.retry_failed and done[key].get("judge_error")):
                continue
            todo.append((key, rec["id"], s["text"]))
    todo.sort()
    print(f"{args.name}: {n_corr} correct rollouts in {root}; judging up to {args.per_problem} per problem", flush=True)
    judge_items(todo, problems, out_path, args.workers, args.per_minute, extra=lambda k: {"task": k[2]})


if __name__ == "__main__":
    main()
