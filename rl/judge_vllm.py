"""On-cluster LLM judge: send judge prompts (same system prompt and user format as judge.py) to vLLM servers.

    python rl/judge_vllm.py --tasks tasks.jsonl.gz --out verdicts.jsonl --urls http://127.0.0.1:8100 [http://...] \
        --chat-kwargs '{"thinking": true}' --concurrency 64 --max-tokens 16384 --temperature 1.0

Output: one line per task, {**key, process_ok, num_steps, errors, judge_error, finish_reason, prompt_tokens,
completion_tokens, reasoning_chars[, ref_process_ok]}. Resumable: keys already in --out are skipped.
"""
import argparse
import gzip
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import judge as J  # noqa: E402


def extract_last_verdict(text):
    """Like judge.extract_json_object, but returns the LAST verdict object: reasoning models may draft a
    {"num_steps", "errors"} object while thinking (Kimi emits its reasoning as plain text) before the final one."""
    found = None
    for start in (i for i, ch in enumerate(text) if ch == "{"):
        depth = 0
        for i, ch in enumerate(text[start:], start):
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    chunk = text[start:i + 1]
                    try:
                        cand = json.loads(chunk)
                    except json.JSONDecodeError:
                        try:
                            cand = json.loads(J._repair_invalid_escapes(chunk))
                        except json.JSONDecodeError:
                            break
                    if isinstance(cand, dict) and "num_steps" in cand and "errors" in cand:
                        found = cand
                    break
    if found is None:
        raise ValueError("no verdict JSON object found")
    return found


def user_content(t):
    return (f"problem_idx: {t['problem_idx']}\n\nProblem:\n{t['problem']}\n\n"
            f"Correct final answer: {t['gt_answer']}\n\nModel's solution attempt:\n{t['solution']}\n")


def call(url, t, args, attempt_budget=5, seed_offset=0):
    payload = {"model": args.served_name, "max_tokens": args.max_tokens, "temperature": args.temperature,
               "top_p": args.top_p, "seed": args.seed + seed_offset,
               "messages": [{"role": "system", "content": J.JUDGE_SYSTEM_PROMPT}, {"role": "user", "content": user_content(t)}]}
    if args.chat_kwargs:
        payload["chat_template_kwargs"] = args.chat_kwargs
    body = json.dumps(payload).encode()
    last = None
    for attempt in range(attempt_budget):
        try:
            req = urllib.request.Request(url + "/v1/chat/completions", data=body, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=args.timeout) as r:
                d = json.loads(r.read())
            ch = d["choices"][0]
            m = ch.get("message") or {}
            reasoning = m.get("reasoning_content") or m.get("reasoning") or ""
            content = m.get("content") or ""
            u = d.get("usage", {})
            return {"content": content, "reasoning_chars": len(reasoning), "finish_reason": ch.get("finish_reason"),
                    "prompt_tokens": u.get("prompt_tokens"), "completion_tokens": u.get("completion_tokens")}, None
        except urllib.error.HTTPError as e:
            last = f"HTTP {e.code}: {e.read().decode()[:200]}"
            if e.code in (400, 422):
                return None, last
        except Exception as e:  # noqa: BLE001
            last = repr(e)[:200]
        time.sleep(min(2 ** attempt * 3, 60))
    return None, f"request failed: {last}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--urls", nargs="+", required=True)
    ap.add_argument("--served-name", default="judge")
    ap.add_argument("--chat-kwargs", type=json.loads, default=None)
    ap.add_argument("--concurrency", type=int, default=64)
    ap.add_argument("--max-tokens", type=int, default=16384)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--timeout", type=int, default=3600)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--retry-failed", action="store_true", help="re-judge rows whose previous verdict failed")
    ap.add_argument("--trunc-retries", type=int, default=2, help="re-sample (new seed) when the output hits max_tokens")
    args = ap.parse_args()

    opener = gzip.open if args.tasks.endswith(".gz") else open
    with opener(args.tasks, "rt") as f:
        tasks = [json.loads(l) for l in f if l.strip()]
    tasks = tasks[args.shard::args.num_shards]
    if args.limit:
        tasks = tasks[: args.limit]
    done, kept = set(), []
    if os.path.exists(args.out):
        with open(args.out) as f:
            for line in f:
                r = json.loads(line)
                k = json.dumps({k: r[k] for k in sorted(r["_key"])}, sort_keys=True) if "_key" in r else None
                if args.retry_failed and r.get("judge_error"):
                    continue                       # dropped: will be judged again
                done.add(k)
                kept.append(line.rstrip("\n"))
        if args.retry_failed:
            with open(args.out, "w") as f:
                f.write("".join(l + "\n" for l in kept))
    todo = [t for t in tasks if json.dumps(t["key"], sort_keys=True) not in done]
    print(f"shard {args.shard}/{args.num_shards}: {len(tasks)} tasks, {len(todo)} to judge on {len(args.urls)} server(s), "
          f"chat_kwargs={args.chat_kwargs}, max_tokens={args.max_tokens}", flush=True)

    lock = threading.Lock()
    stats = {"n": 0, "ok": 0, "c0": 0, "err": 0, "trunc": 0, "ptok": 0, "ctok": 0, "t0": time.time()}
    out = open(args.out, "a")

    def work(i, t):
        url = args.urls[i % len(args.urls)]
        resp, err = call(url, t, args)
        for k in range(args.trunc_retries):          # output hit max_tokens: sample again with another seed
            if resp is None or resp["finish_reason"] != "length":
                break
            resp2, err2 = call(url, t, args, seed_offset=k + 1)
            if resp2 is not None:
                resp, err = resp2, err2
        row = dict(t["key"]); row["_key"] = sorted(t["key"])
        if "ref_process_ok" in t:
            row["ref_process_ok"] = t["ref_process_ok"]
        if resp is None:
            row.update(process_ok=False, num_steps=None, errors=[], judge_error=err)
        elif resp["finish_reason"] == "length":
            row.update(process_ok=False, num_steps=None, errors=[], judge_error=f"truncated at {args.max_tokens} tokens")
        else:
            try:
                v = extract_last_verdict(resp["content"])
                row.update(process_ok=not v.get("errors"), num_steps=v.get("num_steps"), errors=v.get("errors", []), judge_error=None)
            except ValueError:
                row.update(process_ok=False, num_steps=None, errors=[],
                           judge_error=f"unparseable ({resp['finish_reason']}, {len(resp['content'])} chars)")
        if resp is not None:
            row.update({k: resp[k] for k in ("finish_reason", "prompt_tokens", "completion_tokens", "reasoning_chars")})
        with lock:
            out.write(json.dumps(row, ensure_ascii=False) + "\n"); out.flush()
            stats["n"] += 1
            if row["judge_error"]:
                stats["err"] += 1
            else:
                stats["ok"] += 1; stats["c0"] += row["process_ok"]
            if resp:
                stats["trunc"] += resp["finish_reason"] == "length"
                stats["ptok"] += resp["prompt_tokens"] or 0; stats["ctok"] += resp["completion_tokens"] or 0
            if stats["n"] % 50 == 0 or stats["n"] == len(todo):
                el = time.time() - stats["t0"]
                print(f"{stats['n']}/{len(todo)} in {el / 60:.1f} min ({stats['n'] / el * 3600:.0f}/h): C0 {stats['c0']}, "
                      f"errors {stats['err']}, truncated {stats['trunc']}, mean prompt {stats['ptok'] / max(1, stats['n']):.0f} "
                      f"compl {stats['ctok'] / max(1, stats['n']):.0f} tok", flush=True)

    with ThreadPoolExecutor(args.concurrency) as ex:
        futs = [ex.submit(work, i, t) for i, t in enumerate(todo)]
        for f in as_completed(futs):
            f.result()
    out.close()
    print(f"done: {stats}")


if __name__ == "__main__":
    main()
