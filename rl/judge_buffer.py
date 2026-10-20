"""Judge the answer-correct rollouts of a buffer (GC / SC labels for settings A and B).

    python rl/judge_buffer.py louislzh-aime-ro-q9b-v1 [--workers 16] [--retry-failed] [--limit N]

Reads the train shards of the rollout run from S3, keeps the groups with both correct and wrong rollouts (the only
groups GRPO can use) and judges every answer-correct rollout in them with judge.judge_solution (GPT-5.6-luna through
the gateway in .env). Output rl/data/labels/<run>__<judge>.jsonl, one line per rollout:
  {id, sample_idx, process_ok, num_steps, errors, judge_error}
process_ok = (no judge_error and errors == []), the GC/SC split read by train_grpo.py --labels. Resumable: rollouts
already in the file are skipped (--retry-failed re-judges those with a judge_error).
"""
import argparse
import json
import os
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
from dotenv import load_dotenv  # noqa: E402

load_dotenv(os.path.join(os.path.dirname(HERE), ".env"))
import judge as J  # noqa: E402
from common import load_problems_jsonl  # noqa: E402
from summarize_rollouts import EGRESS, iter_shards  # noqa: E402


def judge_with_backoff(problem, gt, solution, pid, tries=6):
    delay = 5.0
    for attempt in range(tries):
        try:
            return J.judge_solution(problem, gt, solution, problem_idx=pid), None
        except Exception as e:  # rate limits, gateway errors, unparseable verdicts after judge.py's own retries
            err = f"{type(e).__name__}: {str(e)[:300]}"
            if attempt == tries - 1:
                return None, err
            time.sleep(delay + random.random() * delay)
            delay = min(delay * 2, 120)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    ap.add_argument("--problems", default=os.path.join(HERE, "data", "train_pool.jsonl"))
    ap.add_argument("--task", default="train")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit", type=int, default=None, help="judge at most N rollouts (smoke test)")
    ap.add_argument("--retry-failed", action="store_true")
    ap.add_argument("--all-groups", action="store_true", help="also judge groups where every rollout is correct")
    args = ap.parse_args()

    judge_name = J.DEFAULT_JUDGE_MODEL.rsplit("/", 1)[-1]
    out_path = os.path.join(HERE, "data", "labels", f"{args.run}__{judge_name}.jsonl")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    done = {}
    if os.path.exists(out_path):
        with open(out_path) as f:
            for line in f:
                r = json.loads(line)
                done[(r["id"], r["sample_idx"])] = r
    problems = {p["id"]: p for p in load_problems_jsonl(args.problems)}

    todo = []
    n_groups = n_mixed = 0
    for task, rec in iter_shards(f"{EGRESS}/{args.run}"):
        if task != args.task:
            continue
        n_groups += 1
        oks = [s["answer_ok"] for s in rec["samples"]]
        mixed = 0 < sum(oks) < len(oks)
        n_mixed += mixed
        if not (mixed or (args.all_groups and all(oks))):
            continue
        for s in rec["samples"]:
            if not s["answer_ok"]:
                continue
            key = (rec["id"], s["sample_idx"])
            if key in done and not (args.retry_failed and done[key].get("judge_error")):
                continue
            todo.append((rec["id"], s["sample_idx"], s["text"]))
    todo.sort()
    if args.limit:
        todo = todo[: args.limit]
    print(f"{n_groups} groups, {n_mixed} mixed; {len(done)} rollouts already judged, {len(todo)} to judge "
          f"with {judge_name} via {os.environ.get('OPENAI_API_BASE', 'default endpoint')}", flush=True)

    lock = threading.Lock()
    stats = {"ok": 0, "c0": 0, "err": 0, "t0": time.time()}

    def work(item):
        pid, si, text = item
        p = problems[pid]
        verdict, err = judge_with_backoff(p["problem"], p["answer"], text, pid)
        row = {"id": pid, "sample_idx": si,
               "process_ok": bool(verdict is not None and not verdict.get("errors")),
               "num_steps": verdict.get("num_steps") if verdict else None,
               "errors": verdict.get("errors", []) if verdict else [],
               "judge_error": err}
        with lock:
            # rewrite the file without a stale failed entry, else append
            if (pid, si) in done:
                done[(pid, si)] = row
                with open(out_path, "w") as f:
                    for r in done.values():
                        f.write(json.dumps(r, ensure_ascii=False) + "\n")
            else:
                done[(pid, si)] = row
                with open(out_path, "a") as f:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
            stats["err" if err else "ok"] += 1
            stats["c0"] += row["process_ok"]
            n = stats["ok"] + stats["err"]
            if n % 50 == 0 or n == len(todo):
                el = time.time() - stats["t0"]
                print(f"{n}/{len(todo)} judged in {el / 60:.1f} min ({el / n:.1f} s each): "
                      f"C0 {stats['c0']}, errors {stats['err']}", flush=True)

    with ThreadPoolExecutor(args.workers) as ex:
        for _ in as_completed([ex.submit(work, it) for it in todo]):
            pass
    rows = list(done.values())
    print(f"done: {len(rows)} labels in {out_path}; GC {sum(r['process_ok'] for r in rows)}, "
          f"SC {sum(1 for r in rows if not r['process_ok'] and not r['judge_error'])}, "
          f"judge errors {sum(1 for r in rows if r['judge_error'])}")


if __name__ == "__main__":
    main()
