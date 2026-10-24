"""Phase 1 of the RL algorithm: sample G rollouts per problem from the initial policy with vLLM.

One process per GPU; problems are sharded round-robin. Each task (name=problems.jsonl) is written to
  <out>/<task>/shard_<i>-of-<n>.jsonl.gz
one line per problem: {id, gt, prompt_ids, samples: [{sample_idx, text, response_ids, finish_reason, n_tokens,
pred, answer_ok[, logprobs]}]}. A shard that already exists (locally or under --upload-prefix) is skipped, so a
preempted pod resumes. Sampling is plain temperature-1 sampling (top_p=1, top_k off) so that the behaviour
policy is exactly pi_theta, which the trainer's importance ratios assume.

    python rl/rollout.py --model /tmp/aime/models/Qwen3.5-9B --task train=rl/data/train_pool.jsonl \
        --out /tmp/aime/out --n 16 --shard 0 --num-shards 8
    python rl/rollout.py --model /tmp/q35tok --task eval=data/problems/aime_2024_2026.jsonl --out /tmp/x --dry-run
"""
import argparse
import gzip
import json
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (ENABLE_THINKING, PROMPT_VERSION, answer_ok, build_messages,  # noqa: E402
                    extract_answer_strict, load_problems_jsonl, problem_seed)


def s3_exists(uri):
    return subprocess.run(["aws", "s3", "ls", uri], capture_output=True).returncode == 0


def render_prompt_ids(tok, problem):
    text = tok.apply_chat_template(build_messages(problem), tokenize=False, add_generation_prompt=True,
                                   enable_thinking=ENABLE_THINKING)
    return text, tok(text, add_special_tokens=False)["input_ids"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="local model dir (or tokenizer dir with --dry-run)")
    ap.add_argument("--task", action="append", required=True, help="name=path/to/problems.jsonl (repeatable)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--upload-prefix", default=None, help="s3 prefix; each finished shard is copied there")
    ap.add_argument("--n", type=int, default=16, help="rollouts per problem (G)")
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sample-offset", type=int, default=0,
                    help="first sample_idx (a run that extends an earlier buffer of G rollouts uses G)")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None, help="first L problems of each task (smoke tests)")
    ap.add_argument("--logprobs", action="store_true", help="also store vLLM's sampled-token logprobs")
    ap.add_argument("--gpu-mem", type=float, default=0.90)
    ap.add_argument("--dry-run", action="store_true", help="render prompts only (no vLLM, no GPU)")
    args = ap.parse_args()

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)
    llm = None
    if not args.dry_run:
        from vllm import LLM
        llm = LLM(model=args.model, dtype="bfloat16", seed=args.seed, max_model_len=args.max_tokens + 1536,
                  gpu_memory_utilization=args.gpu_mem, language_model_only=True)

    for spec in args.task:
        name, path = spec.split("=", 1)
        fname = f"shard_{args.shard:02d}-of-{args.num_shards:02d}.jsonl.gz"
        out_path = os.path.join(args.out, name, fname)
        remote = f"{args.upload_prefix.rstrip('/')}/{name}/{fname}" if args.upload_prefix else None
        if os.path.exists(out_path) or (remote and s3_exists(remote)):
            print(f"[{name}] {fname} exists, skipping", flush=True)
            continue
        problems = load_problems_jsonl(path)[: args.limit][args.shard:: args.num_shards]
        prompts = [render_prompt_ids(tok, p["problem"]) for p in problems]
        if args.dry_run:
            lens = sorted(len(ids) for _, ids in prompts)
            print(f"[{name}] {len(problems)} problems, prompt tokens min/median/max "
                  f"{lens[0]}/{lens[len(lens) // 2]}/{lens[-1]}\n--- first prompt ---\n{prompts[0][0]}")
            continue

        from vllm import SamplingParams
        params = [SamplingParams(n=args.n, temperature=args.temperature, top_p=1.0, top_k=0,
                                 max_tokens=args.max_tokens, seed=problem_seed(args.seed, p["id"]),
                                 logprobs=0 if args.logprobs else None, skip_special_tokens=True)
                  for p in problems]
        t0 = time.time()
        outputs = llm.generate([{"prompt_token_ids": ids} for _, ids in prompts], params, use_tqdm=False)
        n_tok = n_ok = 0
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with gzip.open(out_path + ".tmp", "wt") as f:
            for p, (_, prompt_ids), out in zip(problems, prompts, outputs):
                samples = []
                for c in sorted(out.outputs, key=lambda c: c.index):
                    ok = answer_ok(c.text, p["answer"], c.finish_reason)
                    s = {"sample_idx": c.index + args.sample_offset, "text": c.text, "response_ids": list(c.token_ids),
                         "finish_reason": c.finish_reason, "n_tokens": len(c.token_ids),
                         "pred": extract_answer_strict(c.text), "answer_ok": ok}
                    if args.logprobs and c.logprobs is not None:
                        s["logprobs"] = [round(next(iter(lp.values())).logprob, 5) for lp in c.logprobs]
                    samples.append(s)
                    n_tok += len(c.token_ids)
                    n_ok += ok
                f.write(json.dumps({"id": p["id"], "gt": p["answer"], "prompt_ids": prompt_ids,
                                    "samples": samples}) + "\n")
        os.replace(out_path + ".tmp", out_path)
        dt = time.time() - t0
        print(f"[{name}] shard {args.shard}: {len(problems)} problems x {args.n}, acc {n_ok / max(1, len(problems) * args.n):.3f}, "
              f"{n_tok / 1e6:.2f}M tokens in {dt / 60:.1f} min ({n_tok / max(dt, 1):.0f} tok/s)", flush=True)
        if remote:
            subprocess.run(["aws", "s3", "cp", out_path, remote, "--only-show-errors"], check=True)

    meta = {"prompt_version": PROMPT_VERSION, "enable_thinking": ENABLE_THINKING, **vars(args)}
    print("META " + json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
