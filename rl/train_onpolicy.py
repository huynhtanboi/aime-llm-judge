"""On-policy GRPO, one node: every step samples fresh rollouts from the CURRENT policy with vLLM, computes rewards
and group-normalised advantages, and takes ONE gradient step (so the importance ratio is exactly 1 and the PPO clip is
inactive: this is plain on-policy policy gradient with GRPO advantages).

    torchrun --standalone --nproc_per_node 8 rl/train_onpolicy.py --model /tmp/aime/models/Qwen3.5-9B \
        --problems rl/data/train_pool.jsonl --rule answer --steps 400 --out /tmp/aime/train --upload s3://.../train/<job>

Per rank: one FSDP shard of the policy AND one in-process vLLM engine (TP=1) on the same GPU (vLLM is created first
with gpu_memory_utilization ~0.45; the FSDP state fits beside it). Each step:
  1. weights of the current policy -> HF-layout safetensors in RAM (/tmp, every rank writes a slice) ->
     every rank's vLLM engine reloads them in place (collective_rpc("reload_weights"));
  2. the same `--sample-problems` problems on every rank (deterministic schedule), each rank samples G/world
     rollouts per problem with its own seed; rollouts are all-gathered;
  3. reward rule -> rewards; groups with zero reward variance are dropped; the first `--problems-per-step` usable
     groups are kept; advantages = (r - mean) / (std + 1e-6) within the group;
  4. token-mean policy-gradient loss over all kept rollouts, AdamW step.
Reward rules (no judge needed): answer (1 iff final answer correct; truncated = 0), random (per group, r_i ~
Bernoulli(group accuracy): same advantage scale, no information), finish (1 iff the rollout finished).
Every --eval-every steps (and at the end): held-out evaluation (--eval-task, --eval-n rollouts per problem) written as
rollout.py shards under <out>/eval32/step<k>/<task>/ and uploaded; HF checkpoint saved at the end (and --ckpt-every).
Resume: --resume-from <ckpt dir> --start-step k (optimizer state starts fresh).
metrics.jsonl: one line per step.
"""
import os
import sys

LOCAL_RANK = int(os.environ.get("LOCAL_RANK", 0))
os.environ["CUDA_VISIBLE_DEVICES"] = os.environ.get("CUDA_VISIBLE_DEVICES_ALL", "0,1,2,3,4,5,6,7").split(",")[LOCAL_RANK]
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import argparse  # noqa: E402
import datetime  # noqa: E402
import gzip  # noqa: E402
import json  # noqa: E402
import random  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402

import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import answer_ok, build_messages, ENABLE_THINKING, extract_answer_strict, load_problems_jsonl  # noqa: E402
from train_grpo import assign_to_ranks, build_policy, checkpoint_name, log, write_hf_checkpoint  # noqa: E402

RULES = ("answer", "random", "finish")


# ---------------------------------------------------------------------------
# rewards
# ---------------------------------------------------------------------------

def rewards_for(rule, samples, rng):
    """samples: list of {answer_ok, finish_reason}; returns list of floats."""
    if rule == "answer":
        return [1.0 if s["answer_ok"] else 0.0 for s in samples]
    if rule == "finish":
        return [1.0 if s["finish_reason"] == "stop" else 0.0 for s in samples]
    if rule == "random":
        p = sum(s["answer_ok"] for s in samples) / len(samples)
        return [1.0 if rng.random() < p else 0.0 for _ in samples]
    raise ValueError(rule)


def advantages(rewards):
    m = sum(rewards) / len(rewards)
    sd = (sum((r - m) ** 2 for r in rewards) / len(rewards)) ** 0.5
    return [(r - m) / (sd + 1e-6) for r in rewards], sd


# ---------------------------------------------------------------------------
# weight sync: FSDP -> HF-layout safetensors in RAM -> vLLM reload_weights
# ---------------------------------------------------------------------------

def sync_weights(policy, llm, tied, src_dir, sync_dir, rank, world, step):
    """Every rank all-gathers each parameter (FSDP2 DTensor -> full tensor), keeps a 1/world slice in bf16 on the CPU
    and writes it as one safetensors shard; rank 0 writes the index and copies config/tokenizer files; then every
    rank's vLLM engine reloads the directory in place. (get_model_state_dict(full_state_dict=True, cpu_offload=True)
    materialises the dict on rank 0 only, so it cannot be used for parallel writing.)"""
    from safetensors.torch import save_file
    t0 = time.time()
    out = os.path.join(sync_dir, f"step{step}")
    if rank == 0:
        shutil.rmtree(sync_dir, ignore_errors=True)
        os.makedirs(out)
    dist.barrier()
    mine, index = {}, {}
    fname = f"lm-{rank:02d}-of-{world:02d}.safetensors"
    for i, (name, p) in enumerate(policy.named_parameters()):
        full = p.full_tensor() if hasattr(p, "full_tensor") else p.data        # all ranks take part in the all-gather
        key = checkpoint_name(name)
        if i % world == rank and not (tied and key == "lm_head.weight"):
            mine[key] = full.detach().to(torch.bfloat16).cpu().contiguous()
            index[key] = fname
        del full
    save_file(mine, os.path.join(out, fname), metadata={"format": "pt"})
    del mine
    all_index = [None] * world
    dist.all_gather_object(all_index, index)
    if rank == 0:
        weight_map = {}
        for d in all_index:
            weight_map.update(d)
        with open(os.path.join(out, "model.safetensors.index.json"), "w") as f:
            json.dump({"metadata": {}, "weight_map": weight_map}, f)
        for name in os.listdir(src_dir):           # config, tokenizer, generation config
            q = os.path.join(src_dir, name)
            if os.path.isfile(q) and not name.endswith((".safetensors", ".index.json")):
                shutil.copy2(q, os.path.join(out, name))
    dist.barrier()
    llm.collective_rpc("reload_weights", kwargs={"weights_path": out})
    dist.barrier()
    return time.time() - t0


# ---------------------------------------------------------------------------
# sampling
# ---------------------------------------------------------------------------

def sample(llm, tok, problems, n, max_tokens, seed):
    """Returns per problem a list of n sample dicts (same fields as rollout.py)."""
    from vllm import SamplingParams
    prompts, prompt_ids = [], []
    for p in problems:
        text = tok.apply_chat_template(build_messages(p["problem"]), tokenize=False, add_generation_prompt=True,
                                       enable_thinking=ENABLE_THINKING)
        ids = tok(text, add_special_tokens=False)["input_ids"]
        prompts.append({"prompt_token_ids": ids}); prompt_ids.append(ids)
    params = [SamplingParams(n=n, temperature=1.0, top_p=1.0, top_k=0, max_tokens=max_tokens,
                             seed=seed * 1_000_003 + i, skip_special_tokens=True) for i in range(len(problems))]
    outs = llm.generate(prompts, params, use_tqdm=False)
    result = []
    for p, ids, out in zip(problems, prompt_ids, outs):
        samples = []
        for c in sorted(out.outputs, key=lambda c: c.index):
            samples.append({"text": c.text, "response_ids": list(c.token_ids), "finish_reason": c.finish_reason,
                            "n_tokens": len(c.token_ids), "pred": extract_answer_strict(c.text),
                            "answer_ok": answer_ok(c.text, p["answer"], c.finish_reason)})
        result.append({"id": p["id"], "gt": p["answer"], "prompt_ids": ids, "samples": samples})
    return result


def gather_samples(local, world):
    """all ranks sampled the same problems: merge their samples per problem, renumbering sample_idx."""
    allr = [None] * world
    dist.all_gather_object(allr, local)
    merged = []
    for pi in range(len(local)):
        rec = {k: allr[0][pi][k] for k in ("id", "gt", "prompt_ids")}
        rec["samples"] = []
        for r in range(world):
            for s in allr[r][pi]["samples"]:
                s = dict(s); s["sample_idx"] = len(rec["samples"]); rec["samples"].append(s)
        merged.append(rec)
    return merged


def write_shards(records, out_dir, task, world):
    """rollout.py-compatible shards (problem-partitioned) so summarize/compare/judge tooling works unchanged."""
    os.makedirs(os.path.join(out_dir, task), exist_ok=True)
    for i in range(world):
        with gzip.open(os.path.join(out_dir, task, f"shard_{i:02d}-of-{world:02d}.jsonl.gz"), "wt") as f:
            for rec in records[i::world]:
                f.write(json.dumps({"id": rec["id"], "gt": rec["gt"], "prompt_ids": rec["prompt_ids"],
                                    "samples": rec["samples"]}) + "\n")


def s3cp(src, dst, recursive=False):
    cmd = ["aws", "s3", "cp", src, dst, "--only-show-errors"] + (["--recursive"] if recursive else [])
    subprocess.run(cmd, check=False)


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="HF model dir (initial policy; also the source of config/tokenizer)")
    ap.add_argument("--resume-from", default=None, help="HF checkpoint dir to start the policy from (resume)")
    ap.add_argument("--start-step", type=int, default=0)
    ap.add_argument("--problems", default=os.path.join(HERE, "data", "train_pool.jsonl"))
    ap.add_argument("--rule", required=True, choices=RULES)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--problems-per-step", type=int, default=8, help="usable (mixed-outcome) groups per step")
    ap.add_argument("--sample-problems", type=int, default=12, help="problems sampled per step (oversampling)")
    ap.add_argument("--group-size", type=int, default=32, help="rollouts per problem, split over ranks")
    ap.add_argument("--max-tokens", type=int, default=16384)
    ap.add_argument("--lr", type=float, default=2e-6)
    ap.add_argument("--warmup-steps", type=int, default=10)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--chunk", type=int, default=1024)
    ap.add_argument("--gpu-mem", type=float, default=0.45, help="vLLM share of each GPU")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--upload", default=None, help="s3 prefix for metrics, eval shards and checkpoints")
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--eval-n", type=int, default=32)
    ap.add_argument("--eval-task", action="append", default=None, help="name=path (repeatable); default eval + eval18")
    ap.add_argument("--eval-limit", type=int, default=None)
    ap.add_argument("--ckpt-every", type=int, default=25)
    ap.add_argument("--stop-after-idle", type=int, default=20,
                    help="stop (final checkpoint + eval) after this many consecutive steps without a usable group, "
                         "e.g. the finish rule once nothing is truncated any more")
    args = ap.parse_args()
    if args.eval_task is None:
        root = os.path.dirname(HERE)
        args.eval_task = [f"eval={root}/data/problems/aime_2024_2026.jsonl", f"eval18={root}/data/problems/aime_2018_2020.jsonl"]

    dist.init_process_group("nccl", timeout=datetime.timedelta(hours=3))
    rank, world = dist.get_rank(), dist.get_world_size()
    dev = torch.device("cuda", 0)
    torch.cuda.set_device(dev)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.manual_seed(args.seed * 100 + rank)
    os.makedirs(args.out, exist_ok=True)
    if args.group_size % world:
        raise SystemExit("--group-size must be a multiple of the number of ranks")
    n_per_rank = args.group_size // world

    # ----- vLLM first (it checks free memory at startup), then the FSDP policy beside it -----
    from transformers import AutoTokenizer
    from vllm import LLM
    t0 = time.time()
    start_model = args.resume_from or args.model
    llm = LLM(model=start_model, dtype="bfloat16", seed=args.seed * 100 + rank, max_model_len=args.max_tokens + 1536,
              gpu_memory_utilization=args.gpu_mem, language_model_only=True, enforce_eager=False)
    tok = AutoTokenizer.from_pretrained(args.model)
    log(rank, f"vLLM up in {time.time() - t0:.0f}s")

    from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
    t0 = time.time()
    policy, tied = build_policy(start_model, dev, args.chunk)
    mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
    for layer in policy.text_model.layers:
        layer.to(dev); fully_shard(layer, mp_policy=mp)
    for mod in (policy.text_model.embed_tokens, policy.text_model.norm, policy.text_model.rotary_emb, policy.lm_head):
        mod.to(dev)
    fully_shard(policy, mp_policy=mp)
    opt = torch.optim.AdamW([p for p in policy.parameters() if p.requires_grad], lr=args.lr, betas=(0.9, 0.999), eps=1e-8)
    log(rank, f"policy ready in {time.time() - t0:.0f}s (tied lm_head {tied}); GPU mem used "
              f"{torch.cuda.memory_allocated() / 2**30:.1f} GiB torch + vLLM")

    problems = load_problems_jsonl(args.problems)
    eval_sets = []
    for spec in args.eval_task:
        name, path = spec.split("=", 1)
        eval_sets.append((name, load_problems_jsonl(path)[: args.eval_limit]))

    def schedule(step):           # the same problems on every rank: deterministic in (seed, step)
        rng = random.Random(f"{args.seed}:{step // (len(problems) // args.sample_problems)}")
        order = list(range(len(problems))); rng.shuffle(order)
        k = step % (len(problems) // args.sample_problems)
        return [problems[i] for i in order[k * args.sample_problems:(k + 1) * args.sample_problems]]

    def evaluate(step):
        t0 = time.time()
        for name, probs in eval_sets:
            local = sample(llm, tok, probs, args.eval_n // world, args.max_tokens, seed=10_000 + rank)
            recs = gather_samples(local, world)
            if rank == 0:
                d = os.path.join(args.out, "eval32", f"step{step}")
                write_shards(recs, d, name, world)
                n = sum(len(r["samples"]) for r in recs); ok = sum(s["answer_ok"] for r in recs for s in r["samples"])
                tr = sum(s["finish_reason"] == "length" for r in recs for s in r["samples"])
                log(rank, f"[eval step {step} / {name}] {len(recs)} problems x {args.eval_n}: acc {ok / n:.3f}, "
                          f"truncated {tr / n:.3f}, acc|finished {ok / max(1, n - tr):.3f}")
                if args.upload:
                    s3cp(os.path.join(d, name), f"{args.upload}/eval32/step{step}/{name}", recursive=True)
        dist.barrier()
        log(rank, f"eval done in {(time.time() - t0) / 60:.1f} min")

    def save_ckpt(step):
        from torch.distributed.checkpoint.state_dict import StateDictOptions, get_model_state_dict
        sd = get_model_state_dict(policy, options=StateDictOptions(full_state_dict=True, cpu_offload=True))
        if rank == 0:
            trained = {checkpoint_name(n): t for n, t in sd.items()}
            if tied:
                trained.setdefault("model.language_model.embed_tokens.weight", trained.get("lm_head.weight"))
                trained.pop("lm_head.weight", None)
            d = os.path.join(args.out, f"ckpt_step{step}")
            write_hf_checkpoint(trained, args.model, d)
            json.dump({"step": step, "rule": args.rule, "args": vars(args)}, open(os.path.join(d, "TRAIN_INFO.json"), "w"), indent=1)
            if args.upload:
                s3cp(d, f"{args.upload}/ckpt_step{step}", recursive=True)
            log(rank, f"saved checkpoint step {step}")
        del sd
        dist.barrier()

    metrics_path = os.path.join(args.out, "metrics.jsonl")
    sync_dir = os.path.join(args.out, "_sync")
    rng_reward = random.Random(args.seed * 7 + 1)
    for _ in range(args.start_step):            # keep the random-reward stream aligned with an uninterrupted run
        rng_reward.random()
    idle_streak = 0
    if (args.start_step and args.eval_every and args.start_step % args.eval_every == 0
            and not os.path.isdir(os.path.join(args.out, "eval32", f"step{args.start_step}"))):
        log(rank, f"resumed at step {args.start_step}: its evaluation is missing (preempted during eval), running it now")
        evaluate(args.start_step)
    for step in range(args.start_step, args.steps):
        t_step = time.time()
        # 1. weights -> vLLM (the initial model is already loaded at step 0 / resume)
        t_sync = sync_weights(policy, llm, tied, args.model, sync_dir, rank, world, step) if step > args.start_step else 0.0
        # 2. sample
        t0 = time.time()
        probs = schedule(step)
        local = sample(llm, tok, probs, n_per_rank, args.max_tokens, seed=args.seed * 100 + rank + 1000 * step)
        recs = gather_samples(local, world)
        t_gen = time.time() - t0
        # 3. rewards and advantages (identical on every rank: same records, same rng sequence)
        groups, n_all_ok, n_all_bad = [], 0, 0
        for rec in recs:
            r = rewards_for(args.rule, rec["samples"], rng_reward)
            adv, sd = advantages(r)
            if sd == 0:
                n_all_ok += all(s["answer_ok"] for s in rec["samples"]); n_all_bad += not any(s["answer_ok"] for s in rec["samples"])
                continue
            if len(groups) < args.problems_per_step:
                groups.append({"rec": rec, "rewards": r, "adv": adv})
        acc_batch = sum(s["answer_ok"] for rec in recs for s in rec["samples"]) / sum(len(rec["samples"]) for rec in recs)
        trunc_batch = sum(s["finish_reason"] == "length" for rec in recs for s in rec["samples"]) / sum(len(rec["samples"]) for rec in recs)
        if not groups:
            log(rank, f"step {step + 1}: no usable group (all-correct {n_all_ok}, all-wrong {n_all_bad}); no update")
            m = {"step": step + 1, "rule": args.rule, "sampled_problems": len(recs), "groups": 0, "all_correct": n_all_ok,
                 "all_wrong": n_all_bad, "batch_acc": round(acc_batch, 4), "batch_trunc": round(trunc_batch, 4),
                 "sec_sync": round(t_sync, 1), "sec_gen": round(t_gen, 1), "sec": round(time.time() - t_step, 1)}
        else:
            # 4. one policy-gradient step, token-mean over the kept rollouts
            t0 = time.time()
            lr = args.lr * min(1.0, (step + 1) / args.warmup_steps) if args.warmup_steps else args.lr
            for pg in opt.param_groups:
                pg["lr"] = lr
            keys = [(gi, si) for gi, g in enumerate(groups) for si in range(len(g["rec"]["samples"]))]
            n_tok = {k: len(groups[k[0]]["rec"]["samples"][k[1]]["response_ids"]) for k in keys}
            full_len = lambda k: len(groups[k[0]]["rec"]["prompt_ids"]) + n_tok[k]   # noqa: E731
            total_tokens = sum(n_tok.values())
            mine = assign_to_ranks(keys, world, full_len)[rank]
            acc = torch.zeros(4, device=dev, dtype=torch.float64)      # loss sum, entropy sum, tokens, tokens with adv>0
            for key in mine:
                dummy = key is None
                k = min(keys, key=full_len) if dummy else key
                g = groups[k[0]]; s = g["rec"]["samples"][k[1]]
                ids = torch.tensor([g["rec"]["prompt_ids"] + s["response_ids"]], device=dev)
                logp, ent = policy(ids, len(g["rec"]["prompt_ids"]))
                adv = g["adv"][k[1]]
                ratio = torch.exp(logp - logp.detach())                # == 1: on-policy, single update
                tok_loss = -adv * ratio
                scale = 0.0 if dummy else world / total_tokens
                (tok_loss.sum() * scale).backward()
                if not dummy:
                    with torch.no_grad():
                        n = float(logp.numel())
                        acc += torch.tensor([tok_loss.detach().sum().item(), ent.sum().item(), n, n if adv > 0 else 0.0],
                                            device=dev, dtype=torch.float64)
            gn = torch.nn.utils.clip_grad_norm_([p for p in policy.parameters() if p.grad is not None], args.max_grad_norm)
            gn = gn.full_tensor() if hasattr(gn, "full_tensor") else gn
            opt.step(); opt.zero_grad(set_to_none=True)
            dist.all_reduce(acc)
            t_train = time.time() - t0
            tok_total = acc[2].item()
            m = {"step": step + 1, "lr": lr, "rule": args.rule, "sampled_problems": len(recs), "groups": len(groups),
                 "all_correct": n_all_ok, "all_wrong": n_all_bad, "rollouts": len(keys), "tokens": int(tok_total),
                 "batch_acc": round(acc_batch, 4), "batch_trunc": round(trunc_batch, 4),
                 "mean_reward": round(sum(sum(g["rewards"]) for g in groups) / len(keys), 4),
                 "loss": acc[0].item() / tok_total, "entropy": acc[1].item() / tok_total,
                 "pos_adv_token_frac": acc[3].item() / tok_total, "grad_norm": float(gn),
                 "sec_sync": round(t_sync, 1), "sec_gen": round(t_gen, 1), "sec_train": round(t_train, 1),
                 "sec": round(time.time() - t_step, 1)}
        log(rank, json.dumps(m))
        if rank == 0:
            with open(metrics_path, "a") as f:
                f.write(json.dumps(m) + "\n")
            if args.upload and (step + 1) % 10 == 0:
                s3cp(metrics_path, f"{args.upload}/metrics.jsonl")
        idle_streak = idle_streak + 1 if not groups else 0
        stop_idle = args.stop_after_idle and idle_streak >= args.stop_after_idle
        if stop_idle:
            log(rank, f"{idle_streak} consecutive steps without a usable group: the reward has no variance left; stopping")
        last = step + 1 == args.steps or stop_idle
        if args.ckpt_every and ((step + 1) % args.ckpt_every == 0 or last):
            save_ckpt(step + 1)
        if args.eval_every and ((step + 1) % args.eval_every == 0 or last):
            sync_weights(policy, llm, tied, args.model, sync_dir, rank, world, step + 1)
            evaluate(step + 1)
        if stop_idle:
            break
    if rank == 0 and args.upload:
        s3cp(metrics_path, f"{args.upload}/metrics.jsonl")
        subprocess.run(["bash", "-c", f"date -u +%FT%TZ | aws s3 cp - {args.upload}/TRAIN_DONE --only-show-errors"], check=False)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
