"""Build judge task files (jsonl.gz) for the on-cluster judge (rl/judge_vllm.py) and upload them to S3.

    # validation set: 1,000 rollouts already judged by GPT-5.6-luna (500 GC + 500 SC), to measure agreement
    python rl/make_judge_tasks.py validation --out judge_val_1000

    # production: all answer-correct rollouts of a buffer that still need labels (mixed groups; optional filters)
    python rl/make_judge_tasks.py buffer /tmp/aime_buf/louislzh-aime-ro-q9b-v1x --with /tmp/aime_buf/louislzh-aime-ro-q9b-v1 \
        --need-finished-wrong --out judge_v1x
    python rl/make_judge_tasks.py buffer /tmp/aime_mr/louislzh-aime-ro-pb-r2 --out judge_pb_r2

    # evaluation outputs: first K correct rollouts per problem (process quality)
    python rl/make_judge_tasks.py eval /tmp/aime_eval/louislzh-aime-tr-pa-q9b-s0 --name pa-s0 --per-problem 8 --out judge_eval_pa_s0

One task per line: {key: {...}, problem_idx, problem, gt_answer, solution, [ref_process_ok, ref_errors]}.
Uploaded to s3://agi-dataprep-us-east-1/louislzh/aime/judge_in/<out>.jsonl.gz (pods read this bucket).
"""
import argparse
import glob
import gzip
import json
import os
import random
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
from common import load_problems_jsonl, read_jsonl_gz  # noqa: E402
from summarize_rollouts import iter_shards  # noqa: E402
import judge as J  # noqa: E402

S3_IN = "s3://agi-dataprep-us-east-1/louislzh/aime/judge_in"
EVAL_FILES = [os.path.join(os.path.dirname(HERE), "data", "problems", f) for f in ("aime_2024_2026.jsonl", "aime_2018_2020.jsonl")]


def train_problems():
    return {p["id"]: {"problem": p["problem"], "answer": int(p["answer"])} for p in load_problems_jsonl(os.path.join(HERE, "data", "train_pool.jsonl"))}


def eval_problems():
    return {pid: {"problem": p["problem"], "answer": int(p["answer"])} for pid, p in J.load_problems(EVAL_FILES).items()}


def write_and_upload(tasks, out):
    path = f"/tmp/{out}.jsonl.gz"
    with gzip.open(path, "wt") as f:
        for t in tasks:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")
    subprocess.run(["aws", "s3", "cp", path, f"{S3_IN}/{out}.jsonl.gz", "--only-show-errors"], check=True)
    print(f"{len(tasks)} tasks -> {S3_IN}/{out}.jsonl.gz")


def cmd_validation(args):
    P = train_problems()
    labels = [json.loads(l) for l in open(os.path.join(HERE, "data", "labels", "louislzh-aime-ro-q9b-v1__gpt-5.6-luna.jsonl"))]
    labels = [r for r in labels if not r.get("judge_error")]
    rng = random.Random(args.seed)
    gc = rng.sample([r for r in labels if r["process_ok"]], args.n // 2)
    sc = rng.sample([r for r in labels if not r["process_ok"]], args.n - args.n // 2)
    want = {(r["id"], r["sample_idx"]): r for r in gc + sc}
    tasks = []
    for _, rec in iter_shards("/tmp/aime_buf/louislzh-aime-ro-q9b-v1"):
        for s in rec["samples"]:
            r = want.get((rec["id"], s["sample_idx"]))
            if r:
                tasks.append({"key": {"id": rec["id"], "sample_idx": s["sample_idx"]}, "problem_idx": rec["id"],
                              "problem": P[rec["id"]]["problem"], "gt_answer": P[rec["id"]]["answer"], "solution": s["text"],
                              "ref_process_ok": r["process_ok"], "ref_errors": r["errors"]})
    assert len(tasks) == len(want), (len(tasks), len(want))
    tasks.sort(key=lambda t: (t["key"]["id"], t["key"]["sample_idx"]))
    write_and_upload(tasks, args.out)


def cmd_buffer(args):
    P = train_problems()
    by = {}
    for r in [args.run] + list(args.with_runs):
        for task, rec in iter_shards(r):
            if task != "train":
                continue
            g = by.setdefault(rec["id"], {"mine": [], "all": []})
            g["all"] += rec["samples"]
            if r == args.run:
                g["mine"] += rec["samples"]
    tasks = []
    for pid, g in sorted(by.items()):
        oks = [s["answer_ok"] for s in g["all"]]
        if not (0 < sum(oks) < len(oks)):
            continue
        if args.need_finished_wrong and not any((not s["answer_ok"]) and s.get("finish_reason") == "stop" for s in g["all"]):
            continue
        for s in g["mine"]:
            if s["answer_ok"]:
                tasks.append({"key": {"id": pid, "sample_idx": s["sample_idx"]}, "problem_idx": pid, "problem": P[pid]["problem"],
                              "gt_answer": P[pid]["answer"], "solution": s["text"]})
    write_and_upload(tasks, args.out)


def cmd_eval(args):
    P = eval_problems()
    done = set()
    if args.exclude_labelled:      # keys already judged for this model (any judge file): extend 8 -> 32 per problem without re-judging
        for path in glob.glob(os.path.join(HERE, "data", "labels", "eval", f"{args.name}__{args.exclude_labelled}.jsonl")):
            for line in open(path):
                r = json.loads(line)
                if not r.get("judge_error"):
                    done.add((r["task"], r["id"], r["sample_idx"]))
    tasks = []
    for task, rec in iter_shards(args.run):
        if task not in args.tasks.split(","):
            continue
        correct = sorted((s for s in rec["samples"] if s["answer_ok"]), key=lambda s: s["sample_idx"])
        if args.select == "random":
            # PLAN_N 2.4: a uniform random sample of the correct outputs, reproducible from (seed, task, problem id)
            rng = random.Random(f"{args.seed}:{task}:{rec['id']}")
            chosen = sorted(rng.sample(correct, min(args.per_problem, len(correct))), key=lambda s: s["sample_idx"])
        else:                      # legacy sections 6-9: the first K correct rollouts by sample_idx
            chosen = correct[: args.per_problem]
        for s in chosen:
            if (task, rec["id"], s["sample_idx"]) in done:
                continue
            tasks.append({"key": {"id": rec["id"], "sample_idx": s["sample_idx"], "task": task, "model": args.name},
                          "problem_idx": rec["id"], "problem": P[rec["id"]]["problem"], "gt_answer": P[rec["id"]]["answer"],
                          "solution": s["text"]})
    tasks.sort(key=lambda t: (t["key"]["task"], t["key"]["id"], t["key"]["sample_idx"]))
    if args.select == "random":
        print(f"selection: uniform random {args.per_problem} of the correct outputs per problem, seed {args.seed}")
    write_and_upload(tasks, args.out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("validation"); a.add_argument("--n", type=int, default=1000); a.add_argument("--seed", type=int, default=0)
    a.add_argument("--out", required=True); a.set_defaults(func=cmd_validation)
    b = sub.add_parser("buffer"); b.add_argument("run"); b.add_argument("--with", dest="with_runs", nargs="*", default=[])
    b.add_argument("--need-finished-wrong", action="store_true"); b.add_argument("--out", required=True); b.set_defaults(func=cmd_buffer)
    e = sub.add_parser("eval"); e.add_argument("run"); e.add_argument("--name", required=True); e.add_argument("--per-problem", type=int, default=8)
    e.add_argument("--select", choices=("first", "random"), default="first", help="which correct rollouts to judge: first K by "
                   "sample_idx (legacy) or a seeded uniform random K (PLAN_N 2.4; the seed is recorded in the task file name)")
    e.add_argument("--seed", type=int, default=0)
    e.add_argument("--tasks", default="eval,eval18", help="comma-separated eval task names in the run dir (e.g. dev)")
    e.add_argument("--exclude-labelled", default=None, metavar="JUDGE", help="skip keys already in data/labels/eval/<name>__<JUDGE>.jsonl")
    e.add_argument("--out", required=True); e.set_defaults(func=cmd_eval)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
