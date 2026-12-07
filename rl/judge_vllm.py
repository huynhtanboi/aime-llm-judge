"""On-cluster LLM judge: send judge prompts (same system prompt and user format as judge.py) to vLLM servers.

    python rl/judge_vllm.py --tasks a.jsonl.gz [b.jsonl.gz ...] --out-dir /tmp/judge --urls http://127.0.0.1:8100 [...] \
        --chat-kwargs '{"thinking": true}' --concurrency 64 --max-tokens 32768 --temperature 1.0

All task files are judged in ONE request pool (so the GPUs stay busy until the very last request instead of idling in
a tail at the end of every file); verdicts are written per file to <out-dir>/<task>.verdicts.jsonl, where <task> is the
file name without .jsonl.gz. Row: {**key, process_ok, num_steps, errors, judge_error, finish_reason, prompt_tokens,
completion_tokens, reasoning_chars[, ref_process_ok]}. Resumable: keys already in a verdicts file are skipped
(--retry-failed re-judges rows whose previous verdict failed).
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
    if "zma" in t:
        from zma.cloud_tasks import messages
        api = t["zma"]["api"]
        try:
            payload["messages"] = messages(t)
            if os.environ.get("MODEL", "Kimi-K2.6") != "Kimi-K2.6":
                raise ValueError("ZMA task requires a Kimi-K2.6 worker")
        except (ValueError, KeyError) as exc:
            return None, str(exc)
        payload.update(chat_template_kwargs=api["chat_template_kwargs"], max_tokens=api["max_tokens"],
                       temperature=api["temperature"], top_p=api["top_p"], seed=api["seed"] + seed_offset)
    body = json.dumps(payload).encode()
    last = None
    for attempt in range(attempt_budget):
        try:
            req = urllib.request.Request(url + "/v1/chat/completions", data=body, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=t.get("zma", {}).get("api", {}).get("timeout", args.timeout)) as r:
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


def task_name(path):
    base = os.path.basename(path)
    for suf in (".jsonl.gz", ".jsonl"):
        if base.endswith(suf):
            return base[: -len(suf)]
    return base


def load_done(path, retry_failed):
    """Keys already judged in a verdicts file; with retry_failed, failed rows are dropped from the file."""
    done, kept = set(), []
    if not os.path.exists(path):
        return done
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            if retry_failed and r.get("judge_error"):
                continue
            done.add(json.dumps({k: r[k] for k in sorted(r["_key"])}, sort_keys=True))
            kept.append(line.rstrip("\n"))
    if retry_failed:
        with open(path, "w") as f:
            f.write("".join(l + "\n" for l in kept))
    return done


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tasks", nargs="+", required=True, help="one or more task files (.jsonl[.gz])")
    ap.add_argument("--out-dir", required=True, help="verdicts go to <out-dir>/<task>.verdicts.jsonl")
    ap.add_argument("--urls", nargs="+", required=True)
    ap.add_argument("--served-name", default="judge")
    ap.add_argument("--chat-kwargs", type=json.loads, default=None)
    ap.add_argument("--concurrency", type=int, default=64)
    ap.add_argument("--max-tokens", type=int, default=16384)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--timeout", type=int, default=3600)
    ap.add_argument("--limit", type=int, default=None, help="per task file")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, nargs="*", default=None, help="per task file (same length as --tasks); overrides --shard")
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--retry-failed", action="store_true", help="re-judge rows whose previous verdict failed")
    ap.add_argument("--trunc-retries", type=int, default=2, help="re-sample (new seed) when the output hits max_tokens")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    shards = args.shards if args.shards else [args.shard] * len(args.tasks)
    if len(shards) != len(args.tasks):
        raise SystemExit("--shards must have one entry per --tasks file")
    todo, outs, per_file = [], {}, {}
    for path, shard in zip(args.tasks, shards):
        name = task_name(path)
        opener = gzip.open if path.endswith(".gz") else open
        with opener(path, "rt") as f:
            tasks = [json.loads(l) for l in f if l.strip()]
        tasks = tasks[shard::args.num_shards]
        if args.limit:
            tasks = tasks[: args.limit]
        vpath = os.path.join(args.out_dir, f"{name}.verdicts.jsonl")
        if name not in outs:
            done = load_done(vpath, args.retry_failed)
            outs[name] = open(vpath, "a"); per_file[name] = done
        done = per_file[name]
        mine = [t for t in tasks if json.dumps(t["key"], sort_keys=True) not in done]
        todo += [(name, t) for t in mine]
        print(f"{name}: shard {shard}/{args.num_shards}: {len(tasks)} tasks, {len(mine)} to judge", flush=True)
    print(f"{len(todo)} requests in one pool on {len(args.urls)} server(s), chat_kwargs={args.chat_kwargs}, "
          f"max_tokens={args.max_tokens}, concurrency={args.concurrency}", flush=True)

    lock = threading.Lock()
    stats = {"n": 0, "ok": 0, "c0": 0, "err": 0, "trunc": 0, "ptok": 0, "ctok": 0, "t0": time.time()}

    def work(i, name, t):
        url = args.urls[i % len(args.urls)]
        resp, err = call(url, t, args)
        for k in range(t.get("zma", {}).get("api", {}).get("trunc_retries", args.trunc_retries)):
            if resp is None or resp["finish_reason"] != "length":
                break
            resp2, err2 = call(url, t, args, seed_offset=k + 1)
            if resp2 is not None:
                resp, err = resp2, err2
        if "zma" in t and resp is not None and resp["finish_reason"] != "length":
            # ZMA verdicts are structured JSON with quoted excerpts; Kimi mis-formats ~25% of them (glued or doubled
            # quote strings, no final object). Re-sample with a new seed up to parse_retries times (default 2) and keep
            # the first decodable answer, so a format slip does not mask a whole training group.
            from zma.cloud_tasks import decode
            for k in range(t["zma"].get("api", {}).get("parse_retries", 2)):
                try:
                    decode(t, resp["content"]); break
                except (ValueError, KeyError, TypeError, AttributeError):
                    resp2, err2 = call(url, t, args, seed_offset=100 + k)
                    if resp2 is not None and resp2["finish_reason"] != "length":
                        resp, err = resp2, err2
                        resp["parse_retries"] = k + 1
        row = dict(t["key"]); row["_key"] = sorted(t["key"])
        if "ref_process_ok" in t:
            row["ref_process_ok"] = t["ref_process_ok"]
        if resp is None:
            row.update(process_ok=False, num_steps=None, errors=[], judge_error=err)
        elif resp["finish_reason"] == "length":
            row.update(process_ok=False, num_steps=None, errors=[], judge_error=f"truncated at {args.max_tokens} tokens")
        else:
            try:
                if "zma" in t:
                    from zma.cloud_tasks import decode
                    v = decode(t, resp["content"])
                    row.update(zma_verdict=v, process_ok=None, errors=[], num_steps=None, judge_error=None)
                else:
                    v = extract_last_verdict(resp["content"])
                    row.update(process_ok=not v.get("errors"), num_steps=v.get("num_steps"), errors=v.get("errors", []), judge_error=None)
            except (ValueError, KeyError, TypeError, AttributeError) as exc:
                # ZMA verdicts: say WHY (JSON not found vs. validation rule), so failure modes are visible in the logs
                why = f": {type(exc).__name__}: {str(exc)[:120]}" if "zma" in t else ""
                row.update(process_ok=False, num_steps=None, errors=[],
                           judge_error=f"unparseable ({resp['finish_reason']}, {len(resp['content'])} chars){why}")
        if resp is not None and (t.get('zma', {}).get('method') == 'judge_correction' or (t.get('zma') and row.get('judge_error'))):
            row['raw_feedback'] = resp['content'][:60000]      # keep the raw text of every failed ZMA verdict for diagnosis
        if resp is not None:
            row.update({k: resp[k] for k in ("finish_reason", "prompt_tokens", "completion_tokens", "reasoning_chars")})
            if resp.get("parse_retries"):
                row["parse_retries"] = resp["parse_retries"]
        with lock:
            out = outs[name]
            out.write(json.dumps(row, ensure_ascii=False) + "\n"); out.flush()
            stats["n"] += 1
            if row["judge_error"]:
                stats["err"] += 1
            else:
                stats["ok"] += 1; stats["c0"] += bool(row["process_ok"])
            if resp:
                stats["trunc"] += resp["finish_reason"] == "length"
                stats["ptok"] += resp["prompt_tokens"] or 0; stats["ctok"] += resp["completion_tokens"] or 0
            if stats["n"] % 50 == 0 or stats["n"] == len(todo):
                el = time.time() - stats["t0"]
                print(f"{stats['n']}/{len(todo)} in {el / 60:.1f} min ({stats['n'] / el * 3600:.0f}/h): C0 {stats['c0']}, "
                      f"errors {stats['err']}, truncated {stats['trunc']}, mean prompt {stats['ptok'] / max(1, stats['n']):.0f} "
                      f"compl {stats['ctok'] / max(1, stats['n']):.0f} tok", flush=True)

    with ThreadPoolExecutor(args.concurrency) as ex:
        futs = [ex.submit(work, i, name, t) for i, (name, t) in enumerate(todo)]
        for f in as_completed(futs):
            f.result()
    for out in outs.values():
        out.close()
    print(f"done: {stats}")


if __name__ == "__main__":
    main()
