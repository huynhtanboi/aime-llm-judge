"""On-policy GRPO, one node. Every chunk samples fresh rollouts from the CURRENT policy with vLLM, scores them (rule
check, and for the judged rules the Kimi judge through the S3 judge queue), computes group-normalised advantages and
takes `--steps-per-chunk` gradient steps on minibatches of `--problems-per-step` groups. With one step per chunk
(the default for the unjudged rules) the importance ratio is exactly 1 and the PPO clip is inactive; with several
steps per chunk the old log-probs are computed once per chunk and the standard clipped surrogate is used.

    torchrun --standalone --nproc_per_node 8 rl/train_onpolicy.py --model /tmp/aime/models/Qwen3.5-9B \
        --rule answer --steps 400 --out /tmp/aime/train --upload s3://.../train/<job>
    ... --rule clean --judge-prefix q4 --judge-shards 4 --chunk-problems 48 --steps-per-chunk 6 --group-size 16

Per rank: one FSDP shard of the policy AND one in-process vLLM engine (TP=1) on the same GPU (vLLM is created first
with gpu_memory_utilization ~0.45; the FSDP state fits beside it). Weight sync: every rank all-gathers each parameter,
writes a 1/world slice as bf16 safetensors to /tmp, and every engine reloads the directory in place.

Reward rules
  answer   1 iff the final answer is correct (truncated = 0)                       standard RLVR
  random   per group r_i ~ Bernoulli(group accuracy): same advantage scale, no information (spurious-reward control)
  finish   1 iff the rollout finished
  clean    judge: correct & error-free reasoning 1, wrong 0, correct & flawed EXCLUDED
  flawed   judge: correct & flawed 1, wrong 0, correct & clean EXCLUDED
  clean_pen  correct & clean 1, correct & flawed 0, wrong 0
  partial  correct 1 - alpha*W[first error]; wrong with an answer beta*(1 - W[first error]); no answer 0 (needs --judge-all)
Judged rules send the correct rollouts of mixed groups as a task file to <egress>/aime/judge_in/<judge-prefix>/ and
wait until persistent judge workers (rl/kraken/submit_judge.sh ... QUEUE_PREFIX=<judge-prefix>) have finished all
shards (markers under judge_claims/<prefix>/<task>/<shard>.done; verdicts under judge_bytask/<task>/).

Outputs under --out (mirrored to --upload): metrics.jsonl (one line per step), eval32/step<k>/<task>/ (held-out
evaluation every --eval-every steps, rollout.py shard format), ckpt_step<k>/ (HF checkpoint every --ckpt-every),
train_rollouts/step<k>/train/ (the chunk's rollouts every --snapshot-every steps, with judge labels when judged).
Resume: --resume-from <ckpt dir> --start-step k (k must be a chunk boundary; optimizer state starts fresh).
"""
import os
import sys

LOCAL_RANK = int(os.environ.get("LOCAL_RANK", 0))
os.environ["CUDA_VISIBLE_DEVICES"] = os.environ.get("CUDA_VISIBLE_DEVICES_ALL", "0,1,2,3,4,5,6,7").split(",")[LOCAL_RANK]
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import argparse  # noqa: E402
import gc  # noqa: E402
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

RULES = ("answer", "random", "finish", "clean", "flawed", "clean_pen", "partial", "gate")
JUDGED = ("clean", "flawed", "clean_pen", "partial", "gate")
# partial credit (user 11/15): correct -> 1 - alpha * W[first error]; wrong with a final answer -> beta * (1 - W[first error]);
# no final answer (truncated / nothing extracted) -> 0. W: severity of the first error type (C0 = no error = 0).
DEFAULT_W = {"C0": 0.0, "E1": 1.0, "E2": 0.8, "E3": 0.7, "E4": 0.5, "E5": 0.4, "E6": 0.2, "NOVEL": 0.5}
S3_EG = "s3://obsidian-egress-prod-us-east-1/dataprep-output/louislzh/aime"
# pods cannot write to agi-dataprep (AccessDenied, smoke5 11/9), so training-time judge tasks go to the egress bucket; the q4
# judge workers are started with JUDGE_IN=.../aime/judge_in so they list this location (rl/kraken/pod_judge.sh)
S3_IN = f"{S3_EG}/judge_in"


# ---------------------------------------------------------------------------
# rewards
# ---------------------------------------------------------------------------

def label_of(s):
    """IC / GC / SC / UNK (correct but no judge verdict)."""
    if not s["answer_ok"]:
        return "IC"
    ok = s.get("process_ok")
    return "UNK" if ok is None else ("GC" if ok else "SC")


def has_answer(s):
    return s["finish_reason"] == "stop" and s.get("pred") is not None


def first_error(s):
    """Type of the earliest judged error (C0 = none); None when the sample has no usable verdict."""
    if s.get("process_ok") is None:
        return None
    errs = s.get("errors") or []
    if s["process_ok"] or not errs:
        return "C0"
    return min(errs, key=lambda e: (e.get("start_step") if isinstance(e.get("start_step"), int) else 10 ** 9))["type"]


def shuffle_gate(samples, rng):
    """H-pi (PLAN_N 7.1): uniformly permute the judge verdicts among the correct rollouts of ONE group that have a verdict;
    wrong rollouts are untouched. The true verdict is kept in process_ok_true and the donor's sample_idx in label_src.
    Returns (shuffleable, n_changed): shuffleable = the correct subset has >= 2 rollouts and both GC and SC, i.e. the
    permutation can actually break the trajectory-label correspondence; n_changed = rollouts whose label changed."""
    idx = [i for i, s in enumerate(samples) if s["answer_ok"] and s.get("process_ok") is not None]
    labs = [bool(samples[i]["process_ok"]) for i in idx]
    perm = list(range(len(idx)))
    rng.shuffle(perm)
    for j, i in enumerate(idx):
        samples[i]["process_ok_true"] = labs[j]
        samples[i]["process_ok"] = labs[perm[j]]
        samples[i]["label_src"] = samples[idx[perm[j]]]["sample_idx"]
    shuffleable = len(idx) >= 2 and 0 < sum(labs) < len(labs)
    return shuffleable, sum(labs[perm[j]] != labs[j] for j in range(len(idx)))


def rewards_for(rule, samples, rng, alpha=0.2, beta=0.2, W=DEFAULT_W, sc_reward=0.0):
    """Returns a list of float rewards or None (excluded) per sample."""
    if rule == "gate":
        # PLAN_N 7.1 / 8.1: GC 1, SC c (--sc-reward; c=0 is H, c=1 is O with judging), IC 0 (wrong or no answer).
        # A correct rollout without a verdict (judge failure) is None: the caller masks its whole group (PLAN_N 4.4).
        out = []
        for s in samples:
            lab = label_of(s)
            out.append(1.0 if lab == "GC" else sc_reward if lab == "SC" else 0.0 if lab == "IC" else None)
        return out
    if rule == "answer":
        return [1.0 if s["answer_ok"] else 0.0 for s in samples]
    if rule == "finish":
        return [1.0 if s["finish_reason"] == "stop" else 0.0 for s in samples]
    if rule == "random":
        p = sum(s["answer_ok"] for s in samples) / len(samples)
        return [1.0 if rng.random() < p else 0.0 for _ in samples]
    if rule == "partial":
        out = []
        for s in samples:
            if not has_answer(s):
                out.append(0.0); continue
            e = first_error(s)
            if e is None:                       # judged but no usable verdict: excluded
                out.append(None); continue
            w = W.get(e, W["NOVEL"])
            out.append(1.0 - alpha * w if s["answer_ok"] else beta * (1.0 - w))
        return out
    table = {"clean": {"GC": 1.0, "IC": 0.0}, "flawed": {"SC": 1.0, "IC": 0.0},
             "clean_pen": {"GC": 1.0, "SC": 0.0, "IC": 0.0}}[rule]
    return [table.get(label_of(s)) for s in samples]


def advantages(rewards, norm="std"):
    """rewards may contain None (excluded); returns (adv list with None kept, std over the included ones).
    norm="std": GRPO (r - mean) / std; norm="none": Dr. GRPO (Liu et al. 2025) r - mean, so that reward gaps keep their size."""
    inc = [r for r in rewards if r is not None]
    if len(inc) < 2:
        return [None] * len(rewards), 0.0
    m = sum(inc) / len(inc)
    sd = (sum((r - m) ** 2 for r in inc) / len(inc)) ** 0.5
    if sd < 1e-9:
        return [None] * len(rewards), 0.0
    div = (sd + 1e-6) if norm == "std" else 1.0
    return [None if r is None else (r - m) / div for r in rewards], sd


# ---------------------------------------------------------------------------
# weight sync: FSDP -> HF-layout safetensors in RAM -> vLLM reload_weights
# ---------------------------------------------------------------------------

def full_param(p, dev):
    """The unsharded parameter on `dev` (collective: every rank must call it for the same parameter). With FSDP CPU
    offload the DTensor's local shard lives on the CPU while its mesh is CUDA, so the shard is moved to the GPU and
    re-wrapped before the all-gather (DTensor.full_tensor on a CPU shard would try to all-gather over NCCL on CPU)."""
    if not hasattr(p, "full_tensor"):
        return p.data.to(dev)
    local = p.to_local()
    if local.device.type == "cpu":
        from torch.distributed.tensor import DTensor
        p = DTensor.from_local(local.to(dev, non_blocking=True), p.device_mesh, p.placements, shape=p.shape, stride=p.stride())
    return p.full_tensor()


class Engine:
    """The in-process vLLM engine plus its sleep state. With --vllm-sleep the engine releases its weights and KV cache
    (sleep level 2) while the policy trains or waits for the judge, so the whole GPU is available to the FSDP step, and
    is woken up (weights re-allocated, then reloaded from the sync directory, then KV cache re-allocated) before the
    next generation. Needed on 40 GB A100s, where vLLM's weights alone (17 GB) and the FSDP activations do not fit
    side by side with a useful KV cache."""

    def __init__(self, llm, sleep):
        self.llm, self.sleep_enabled, self.asleep = llm, sleep, False

    def sleep(self):
        if self.sleep_enabled and not self.asleep:
            self.llm.sleep(level=2); self.asleep = True
            torch.cuda.empty_cache()

    def wake(self, weights_dir=None):
        """Wake up; `weights_dir` (HF layout) is loaded in place. Without it the weights are only re-allocated when
        the engine was asleep, which is wrong -- so a sleeping engine must always be woken with a directory."""
        if self.asleep:
            torch.cuda.empty_cache()
            self.llm.wake_up(tags=["weights"])
            if weights_dir is None:
                raise RuntimeError("vLLM was asleep (level 2 discards the weights) and no weights were given to reload")
        if weights_dir is not None:
            self.llm.collective_rpc("reload_weights", kwargs={"weights_path": weights_dir})
        if self.asleep:
            self.llm.wake_up(tags=["kv_cache"]); self.asleep = False

    def generate(self, *a, **k):
        if self.asleep:
            raise RuntimeError("generate called while vLLM is asleep")
        return self.llm.generate(*a, **k)


def sync_weights(policy, llm, tied, src_dir, sync_dir, rank, world, step, dev):
    """Every rank all-gathers each parameter (FSDP2 DTensor -> full tensor), keeps a 1/world slice in bf16 on the CPU
    and writes it as one safetensors shard; rank 0 writes the index and copies config/tokenizer files; then every
    rank's vLLM engine reloads the directory in place."""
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
        full = full_param(p, dev)                                               # all ranks take part in the all-gather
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
    llm.wake(out)                                  # reload in place (and re-allocate first if the engine was asleep)
    dist.barrier()
    if step <= 2:
        f, t = torch.cuda.mem_get_info(dev)
        log(rank, f"[mem] after weight sync + wake-up: {f / 2**30:.1f} GiB free of {t / 2**30:.1f}")
    return time.time() - t0


# ---------------------------------------------------------------------------
# sampling
# ---------------------------------------------------------------------------

def sample(llm, tok, problems, n, max_tokens, seed):
    """Returns per problem {id, gt, prompt_ids, samples: [rollout.py-style sample dicts]}."""
    from vllm import SamplingParams
    prompts, prompt_ids = [], []
    for p in problems:
        text = tok.apply_chat_template(p.get("_messages") or build_messages(p["problem"]), tokenize=False, add_generation_prompt=True,
                                       enable_thinking=ENABLE_THINKING)
        ids = tok(text, add_special_tokens=False)["input_ids"]
        prompts.append({"prompt_token_ids": ids}); prompt_ids.append(ids)
    params = [SamplingParams(n=n, temperature=1.0, top_p=1.0, top_k=0, max_tokens=max_tokens,
                             seed=seed * 1_000_003 + i, skip_special_tokens=True) for i in range(len(problems))]
    outs = llm.generate(prompts, params, use_tqdm=False)   # llm: Engine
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


def write_shards(records, out_dir, task, world, extra_keys=()):
    """rollout.py-compatible shards (problem-partitioned) so summarize/compare/judge tooling works unchanged."""
    os.makedirs(os.path.join(out_dir, task), exist_ok=True)
    keep = ("sample_idx", "text", "response_ids", "finish_reason", "n_tokens", "pred", "answer_ok") + tuple(extra_keys)
    for i in range(world):
        with gzip.open(os.path.join(out_dir, task, f"shard_{i:02d}-of-{world:02d}.jsonl.gz"), "wt") as f:
            for rec in records[i::world]:
                f.write(json.dumps({"id": rec["id"], "gt": rec["gt"], "prompt_ids": rec["prompt_ids"],
                                    "samples": [{k: s.get(k) for k in keep if k in s} for s in rec["samples"]],
                                    **({"correction": rec["correction"]} if "correction" in rec else {})}) + "\n")


def s3cp(src, dst, recursive=False):
    cmd = ["aws", "s3", "cp", src, dst, "--only-show-errors"] + (["--recursive"] if recursive else [])
    r = subprocess.run(cmd, check=False)
    return r.returncode == 0


def s3ls(prefix):
    r = subprocess.run(["aws", "s3", "ls", prefix.rstrip("/") + "/"], capture_output=True, text=True)
    return [l.split()[-1] for l in r.stdout.splitlines() if l.strip()] if r.returncode == 0 else []


# ---------------------------------------------------------------------------
# judge through the S3 queue
# ---------------------------------------------------------------------------

def judge_chunk(recs, problem_text, args, task, rank, fresh=True, poll=30):
    """Broadcast queue failures too, so other ranks do not hang waiting for verdicts."""
    try:
        result = _judge_chunk_impl(recs, problem_text, args, task, rank, fresh, poll)
    except Exception as exc:
        if rank != 0:
            raise
        result = {"__queue_error": type(exc).__name__ + ": " + str(exc)}
        dist.broadcast_object_list([result], src=0)
    if isinstance(result, dict) and "__queue_error" in result:
        raise RuntimeError(result["__queue_error"])
    return result


def _judge_chunk_impl(recs, problem_text, args, task, rank, fresh=True, poll=30):
    """Rank 0: upload the correct rollouts of mixed groups as a judge task, wait for all shards, read verdicts.
    Returns {(id, sample_idx): process_ok or None} on every rank (broadcast)."""
    verdicts = {}
    zma_cfg = getattr(args, "_zma", None)
    if rank == 0:
        tasks = []
        for rec in recs:
            oks = [s["answer_ok"] for s in rec["samples"]]
            if not zma_cfg and not args.judge_all and not (0 < sum(oks) < len(oks)):
                continue
            for s in rec["samples"]:
                if zma_cfg:
                    if (zma_cfg["experiment"] == "judge_correction" or
                            (has_answer(s) and (not s["answer_ok"] or zma_cfg["mode"] == "direction_gate"))):
                        from zma.cloud_tasks import make_task
                        tasks.append(make_task(rec, s, problem_text[rec["id"]], zma_cfg))
                    continue
                # mixed groups' correct rollouts by default; with --judge-all every group, and for the partial rule also the
                # wrong rollouts that gave a final answer (their first error sets the partial credit)
                if s["answer_ok"] or (args.rule == "partial" and has_answer(s)):
                    tasks.append({"key": {"id": rec["id"], "sample_idx": s["sample_idx"]}, "problem_idx": rec["id"],
                                  "problem": problem_text[rec["id"]], "gt_answer": rec["gt"], "solution": s["text"]})
        if zma_cfg and not tasks:
            # Peer ranks are waiting at the final broadcast below; no worker work is needed.
            dist.broadcast_object_list([{}], src=0)
            return {}
        local = f"/tmp/{task}.jsonl.gz"
        with gzip.open(local, "wt") as f:
            for t in tasks:
                f.write(json.dumps(t, ensure_ascii=False) + "\n")
        claims = f"{S3_EG}/judge_claims/{args.judge_prefix}/{task}"
        if fresh and (s3ls(claims) or s3ls(f"{S3_IN}/{args.judge_prefix}").count(f"{task}.jsonl.gz")):
            raise RuntimeError(f"judge task {task} already exists but this chunk was freshly sampled: its verdicts would not "
                               "match these rollouts (resume chain broken?)")
        # A preemption can occur after saving the rollout chunk but before uploading its task.
        upload_task = fresh or (zma_cfg and f"{task}.jsonl.gz" not in s3ls(f"{S3_IN}/{args.judge_prefix}"))
        if upload_task and not s3cp(local, f"{S3_IN}/{args.judge_prefix}/{task}.jsonl.gz"):
            raise RuntimeError(f"could not upload the judge task to {S3_IN}/{args.judge_prefix}/")
        t0 = time.time(); last_done = -1; t_progress = t0
        while True:
            done = sum(1 for n in s3ls(claims) if n.endswith(".done"))
            if done != last_done:
                last_done, t_progress = done, time.time()
            if done >= args.judge_shards:
                break
            if args.judge_wait_exit and time.time() - t0 > args.judge_wait_exit:
                # the judge will take an hour or more: give the node back instead of spinning 8 GPUs (rl/kraken/judged_tick.sh
                # resubmits the run, which reloads this chunk and finds the finished verdicts)
                marker = {"task": task, "done": done, "shards": args.judge_shards, "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
                with open(os.path.join(args.out, "WAITING_JUDGE"), "w") as f:
                    json.dump(marker, f)
                if args.upload:
                    s3cp(os.path.join(args.out, "WAITING_JUDGE"), f"{args.upload}/WAITING_JUDGE")
                log(rank, f"judge has {done}/{args.judge_shards} shards of {task} after {(time.time() - t0) / 60:.0f} min: exiting to free the node")
                verdicts = "WAIT"
                break
            if time.time() - t_progress > args.judge_timeout:
                raise RuntimeError(f"judge made no progress on {task} for {args.judge_timeout}s ({done}/{args.judge_shards} shards)")
            time.sleep(poll)
        rows = []
        for name in ([] if verdicts == "WAIT" else s3ls(f"{S3_EG}/judge_bytask/{task}")):
            s3cp(f"{S3_EG}/judge_bytask/{task}/{name}", f"/tmp/{task}.{name}")
            with open(f"/tmp/{task}.{name}") as verdict_file:
                rows += [json.loads(l) for l in verdict_file if l.strip()]
        if verdicts != "WAIT":
            sent = {(t["key"]["id"], t["key"]["sample_idx"]) for t in tasks}
            expected_hash = {(t["key"]["id"], t["key"]["sample_idx"]): t["key"].get("zma_hash") for t in tasks}
            for r in rows:
                k = (r["id"], r["sample_idx"])
                if k not in sent:
                    raise RuntimeError(f"verdict for {k} of {task} is not one of the {len(sent)} rollouts sent: the task file "
                                       "belongs to other rollouts (resume chain broken?)")
                if zma_cfg and r.get("zma_hash") != expected_hash[k]:
                    raise RuntimeError("Cloud verdict does not match the current rollout/prompt/config")
                if r.get("judge_error"):
                    verdicts.setdefault(k, None)
                else:
                    verdicts[k] = (r.get("zma_verdict") if zma_cfg else
                                   {"process_ok": bool(r["process_ok"]), "errors": r.get("errors") or []})
            if len(verdicts) < 0.9 * len(sent):
                raise RuntimeError(f"only {len(verdicts)} verdicts for {len(sent)} rollouts of {task}")
            n_err = sum(1 for v in verdicts.values() if v is None)
            log(rank, f"judge: {len(tasks)} sent, {len(verdicts)} verdicts ({n_err} failed) in {(time.time() - t0) / 60:.1f} min")
            verdicts = {f"{k[0]}|{k[1]}": v for k, v in verdicts.items()}
    obj = [verdicts]
    dist.broadcast_object_list(obj, src=0)
    return obj[0]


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
    ap.add_argument("--correction-config", default=None, help="exp03 two-turn correction config")
    ap.add_argument("--zma-config", default=None, help="Optional rl/zma experiment config; uses versioned partial-credit judgments via S3")
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--chunk-problems", type=int, default=None, help="problems sampled per chunk (default: --sample-problems)")
    ap.add_argument("--sample-problems", type=int, default=12, help="(unjudged rules) problems sampled per step")
    ap.add_argument("--steps-per-chunk", type=int, default=1)
    ap.add_argument("--problems-per-step", type=int, default=8, help="usable groups per gradient step")
    ap.add_argument("--group-size", type=int, default=32, help="rollouts per problem, split over ranks")
    ap.add_argument("--max-tokens", type=int, default=16384)
    ap.add_argument("--lr", type=float, default=2e-6)
    ap.add_argument("--weight-decay", type=float, default=0.01, help="AdamW decoupled weight decay (sections 7-8 ran with torch's "
                    "default 0.01 without setting it; the PLAN_N protocol sets 0 explicitly)")
    ap.add_argument("--adv-norm", choices=("std", "none"), default="std",
                    help="std: GRPO (r-mean)/std; none: Dr. GRPO r-mean (reward gaps keep their size; the loss is already a batch "
                         "token mean, i.e. no per-response length normalisation)")
    ap.add_argument("--judge-all", action="store_true", help="judge every group (not only mixed ones): all-correct groups "
                    "then get a process signal; the partial rule also judges wrong rollouts with a final answer")
    ap.add_argument("--sc-reward", type=float, default=0.0, help="gate: reward of a correct but flawed rollout (c); GC 1, IC 0")
    ap.add_argument("--shuffle-gate", action="store_true", help="gate: H-pi control -- permute the verdicts uniformly among "
                    "each group's correct rollouts before the reward (PLAN_N 7.1)")
    ap.add_argument("--unk-policy", choices=("exclude", "mask-group"), default=None,
                    help="correct rollout without a judge verdict: exclude it from its group (legacy rules' behaviour) or "
                    "loss-mask the whole group (default for gate, PLAN_N 4.4)")
    ap.add_argument("--minibatch", choices=("cycle", "fixed"), default="cycle",
                    help="several steps per chunk: cycle = shuffled usable groups, wrapping around when the chunk is short "
                    "(legacy, sections 7-8: ~2x reuse with mixed-group judging); fixed = step j trains the chunk's problems "
                    "[j*B, (j+1)*B) exactly once each, B = --problems-per-step (PLAN_N 10.1 Block)")
    ap.add_argument("--loss-denom", choices=("tokens", "fixed"), default="tokens",
                    help="tokens: sum of token losses / tokens trained in the step (legacy); fixed: / (problems-per-step * "
                    "group-size * max-tokens), the constant B*G*L_max of PLAN_N 4.2")
    ap.add_argument("--kl", type=float, default=0.0, help="coefficient of the per-token k3 KL penalty to the INITIAL policy "
                    "(exp(ref-logp) - (ref-logp) - 1, same denominator as the policy loss); 0 = no reference model")
    ap.add_argument("--alpha", type=float, default=0.2, help="partial: penalty scale for a flawed correct answer")
    ap.add_argument("--beta", type=float, default=0.2, help="partial: credit scale for a wrong answer (keep beta < 1 - alpha)")
    ap.add_argument("--weights", default=None, help="partial: first-error severities, e.g. 'E1:1,E2:0.8,E3:0.7,E4:0.5,E5:0.4,E6:0.2,NOVEL:0.5'")
    ap.add_argument("--warmup-steps", type=int, default=10)
    ap.add_argument("--clip", type=float, default=0.2, help="PPO clip (only matters with --steps-per-chunk > 1)")
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--chunk", type=int, default=1024, help="tokens per LM-head chunk")
    ap.add_argument("--gpu-mem", type=float, default=0.45, help="vLLM share of each GPU")
    ap.add_argument("--max-num-seqs", type=int, default=256, help="vLLM max concurrent sequences per rank (the linear-attention "
                    "state cache and the CUDA-graph batch sizes scale with it; 64 is plenty for 16 rollouts per rank)")
    ap.add_argument("--cpu-offload", action="store_true", help="FSDP keeps parameters, gradients and optimizer state in CPU RAM "
                    "(A100 40 GB: the fp32 shards + Adam state, 18 GB/rank, do not fit beside vLLM); the step runs on the CPU")
    ap.add_argument("--vllm-sleep", action="store_true", help="put vLLM to sleep (weights + KV cache released) while training "
                    "or waiting for the judge, so --gpu-mem can be large (A100: 0.8) and the FSDP step still has the GPU")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--upload", default=None, help="s3 prefix for metrics, eval shards, snapshots and checkpoints")
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--eval-n", type=int, default=32)
    ap.add_argument("--eval-task", action="append", default=None, help="name=path[:n] (repeatable; n = rollouts per problem, "
                    "default --eval-n); default eval + eval18")
    ap.add_argument("--eval-limit", type=int, default=None)
    ap.add_argument("--eval-at-start", action="store_true", help="evaluate the initial policy (step 0) before training; with "
                    "--steps 0 this is a pure evaluation job")
    ap.add_argument("--ckpt-every", type=int, default=25)
    ap.add_argument("--snapshot-every", type=int, default=25, help="save the chunk's rollouts every k steps (0 = never)")
    ap.add_argument("--stop-after-idle", type=int, default=20,
                    help="stop after this many consecutive steps without a usable group (e.g. finish rule at 16k)")
    ap.add_argument("--judge-prefix", default=None, help="judge_in/<prefix>/ watched by the judge workers (judged rules)")
    ap.add_argument("--judge-shards", type=int, default=4, help="NSHARDS of the judge workers on that prefix")
    ap.add_argument("--judge-timeout", type=int, default=3 * 3600, help="seconds without judge progress before failing")
    ap.add_argument("--judge-wait-exit", type=int, default=0, help="judged rules: if the judge is not done this many seconds "
                    "after the task was posted, write WAITING_JUDGE and exit 0 (the node is freed; rl/kraken/judged_tick.sh resumes)")
    ap.add_argument("--run-tag", default=None, help="prefix of the judge task names (default: the upload job name); a job "
                    "resumed under a new name passes its predecessor's name so saved chunks and verdicts are reused")
    args = ap.parse_args()
    correction_config = None
    if args.correction_config:
        from zma.runtime import load_config
        correction_config = load_config(args.correction_config)
        if correction_config['experiment'] != 'judge_correction' or args.zma_config:
            raise SystemExit('Use a correction config without --zma-config')
        if args.rule != 'answer' or args.shuffle_gate or args.seed != correction_config['seed']:
            raise SystemExit('Correction needs rule answer, matching seed, no shuffle gate')
        correction_config['training'] = {key: getattr(args, key) for key in correction_config['training']}
        from zma.exp03_judge_correction.feedback import validate_config
        validate_config(correction_config)
    zma_config = None
    if args.zma_config:
        from zma.runtime import load_config
        zma_config = load_config(args.zma_config)
        if zma_config["experiment"] == "judge_correction":
            raise SystemExit("Use --correction-config for exp03")
        if args.rule != "answer" or args.shuffle_gate:
            raise SystemExit("--zma-config requires --rule answer and no --shuffle-gate")
        if not zma_config.get("judge_model"):
            raise SystemExit("ZMA config requires an explicit judge_model")
        if args.adv_norm != "none" or args.loss_denom != "fixed" or args.unk_policy != "mask-group":
            raise SystemExit("ZMA experiments require --adv-norm none --loss-denom fixed --unk-policy mask-group")
        if args.seed != zma_config["seed"]:
            raise SystemExit("Training seed must match ZMA config seed")
        # Record effective CLI values (including short smoke-run overrides), not just config defaults.
        zma_config["training"] = {key: getattr(args, key) for key in zma_config["training"]}
    args._zma = zma_config
    if args.eval_task is None:
        root = os.path.dirname(HERE)
        args.eval_task = [f"eval={root}/data/problems/aime_2024_2026.jsonl", f"eval18={root}/data/problems/aime_2018_2020.jsonl"]
    judged = args.rule in JUDGED or bool(zma_config) or bool(correction_config)
    W = dict(DEFAULT_W)
    if args.weights:
        W.update({k: float(v) for k, v in (kv.split(":") for kv in args.weights.split(","))})
    if args.rule == "partial":
        assert args.beta < 1 - args.alpha, "the best wrong answer must score below the worst correct one"
        if not args.judge_all:
            raise SystemExit("--rule partial needs --judge-all")
    if judged and not args.judge_prefix:
        raise SystemExit("judged rules need --judge-prefix")
    if args.chunk_problems is None:
        args.chunk_problems = args.sample_problems
    if args.start_step % args.steps_per_chunk:
        raise SystemExit("--start-step must be a multiple of --steps-per-chunk")
    if args.unk_policy is None:
        args.unk_policy = "mask-group" if args.rule == "gate" else "exclude"
    if args.rule == "gate" and not args.judge_all:
        raise SystemExit("--rule gate needs --judge-all: every correct rollout is judged (no mixed-group filtering, PLAN_N 4.4)")
    if args.shuffle_gate and args.rule != "gate":
        raise SystemExit("--shuffle-gate only applies to --rule gate")

    dist.init_process_group("nccl", timeout=datetime.timedelta(hours=6))
    rank, world = dist.get_rank(), dist.get_world_size()
    dev = torch.device("cuda", 0)
    torch.cuda.set_device(dev)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.manual_seed(args.seed * 100 + rank)
    os.makedirs(args.out, exist_ok=True)
    if args.group_size % world:
        raise SystemExit("--group-size must be a multiple of the number of ranks")
    n_per_rank = args.group_size // world
    run_tag = args.run_tag or (os.path.basename(args.upload.rstrip("/")) if args.upload else f"local{args.seed}")

    def free_gib(tag):
        f, t = torch.cuda.mem_get_info(dev)
        log(rank, f"[mem] {tag}: {f / 2**30:.1f} GiB free of {t / 2**30:.1f} (torch allocated "
                  f"{torch.cuda.memory_allocated() / 2**30:.1f}, reserved {torch.cuda.memory_reserved() / 2**30:.1f})")

    from transformers import AutoTokenizer
    from vllm import LLM
    start_model = args.resume_from or args.model
    tok = AutoTokenizer.from_pretrained(args.model)

    free_gib("after CUDA init")
    dist.all_reduce(torch.ones(1, device=dev)); torch.cuda.synchronize(); dist.barrier()   # default-group NCCL communicator
    free_gib("after the default NCCL communicator")

    def start_vllm():
        t0 = time.time()
        eng = Engine(LLM(model=start_model, dtype="bfloat16", seed=args.seed * 100 + rank, max_model_len=(correction_config["max_context_tokens"] if correction_config else args.max_tokens + 1536),
                         gpu_memory_utilization=args.gpu_mem, language_model_only=True, enforce_eager=False,
                         enable_sleep_mode=args.vllm_sleep, max_num_seqs=args.max_num_seqs), args.vllm_sleep)
        log(rank, f"vLLM up in {time.time() - t0:.0f}s"); free_gib("after vLLM start")
        return eng

    def build_fsdp():
        from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
        t0 = time.time()
        policy, tied = build_policy(start_model, dev, args.chunk)
        mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
        shard_kw = {}
        if args.cpu_offload:
            from torch.distributed.fsdp import CPUOffloadPolicy
            shard_kw["offload_policy"] = CPUOffloadPolicy()
        for layer in policy.text_model.layers:
            if not args.cpu_offload:
                layer.to(dev)
            fully_shard(layer, mp_policy=mp, **shard_kw)
        for mod in (policy.text_model.embed_tokens, policy.text_model.norm, policy.text_model.rotary_emb, policy.lm_head):
            if not args.cpu_offload:
                mod.to(dev)
        if args.cpu_offload:                         # offloaded parameters live on the CPU, but buffers (rotary inv_freq) must not
            for mod in policy.modules():
                for n, b in list(mod.named_buffers(recurse=False)):
                    mod._buffers[n] = b.to(dev)
        fully_shard(policy, mp_policy=mp, **shard_kw)
        opt = torch.optim.AdamW([p for p in policy.parameters() if p.requires_grad], lr=args.lr, betas=(0.9, 0.999), eps=1e-8,
                                weight_decay=args.weight_decay, foreach=True)
        # NCCL allocates a communicator's buffers at its first collective. Force that now for the default group and the FSDP
        # mesh group: on 40 GB A100s the first all_gather after generation ran out of memory because vLLM had already sized
        # its KV cache from the free memory (a100-smoke1, 12/2).
        mesh = next(p for p in policy.parameters() if hasattr(p, "device_mesh")).device_mesh
        dist.all_reduce(torch.ones(1, device=dev), group=mesh.get_group())
        torch.cuda.synchronize(); dist.barrier()
        ref = None
        if args.kl > 0:
            # frozen copy of the INITIAL policy (args.model, never the resume checkpoint) for the KL penalty; bf16, no grads
            ref, _ = build_policy(args.model, dev, args.chunk)
            ref.to(torch.bfloat16); ref.eval(); ref.requires_grad_(False)
            for layer in ref.text_model.layers:
                if not args.cpu_offload:
                    layer.to(dev)
                fully_shard(layer, mp_policy=mp, **shard_kw)
            for mod in (ref.text_model.embed_tokens, ref.text_model.norm, ref.text_model.rotary_emb, ref.lm_head):
                if not args.cpu_offload:
                    mod.to(dev)
            if args.cpu_offload:
                for mod in ref.modules():
                    for n, b in list(mod.named_buffers(recurse=False)):
                        mod._buffers[n] = b.to(dev)
            fully_shard(ref, mp_policy=mp, **shard_kw)
        log(rank, f"policy ready in {time.time() - t0:.0f}s (tied lm_head {tied}, cpu offload {args.cpu_offload}, "
                  f"kl ref {ref is not None})")
        free_gib("after FSDP + NCCL warm-up")
        gc.collect(); torch.cuda.empty_cache()        # fully_shard stages the fp32 parameters through the GPU: ~8 GiB stays cached
        free_gib("after empty_cache")
        return policy, tied, opt, ref

    if args.cpu_offload:
        # the FSDP state lives in CPU RAM, so it goes first and vLLM then sizes its KV cache from what is really free
        policy, tied, opt, ref = build_fsdp()
        llm = start_vllm()
    else:
        # vLLM first (it measures free memory at startup), then the FSDP shards beside it on the GPU
        llm = start_vllm()
        policy, tied, opt, ref = build_fsdp()

    def clip_grads():
        """Global grad-norm clip. With CPU offload the sharded gradients are CPU tensors on a CUDA mesh, so the norm is
        reduced by hand: the shards of one parameter are disjoint, so the squared norms add up across ranks."""
        grads = [p.grad for p in policy.parameters() if p.grad is not None]
        if not args.cpu_offload:
            gn = torch.nn.utils.clip_grad_norm_([p for p in policy.parameters() if p.grad is not None], args.max_grad_norm)
            return gn.full_tensor() if hasattr(gn, "full_tensor") else gn
        locs = [g.to_local() if hasattr(g, "to_local") else g for g in grads]
        sq = torch.zeros((), dtype=torch.float64)
        for g in locs:
            sq += g.double().pow(2).sum()
        sq = sq.to(dev); dist.all_reduce(sq)
        gn = sq.sqrt()
        coef = (args.max_grad_norm / (gn + 1e-6)).clamp(max=1.0).item()
        if coef < 1.0:
            torch._foreach_mul_(locs, coef)
        return gn

    problems = load_problems_jsonl(args.problems)
    problem_text = {p["id"]: p["problem"] for p in problems}
    eval_sets = []
    for spec in args.eval_task:
        name, path = spec.split("=", 1)
        n_eval = args.eval_n
        if ":" in path and path.rsplit(":", 1)[1].isdigit():
            path, n_eval = path.rsplit(":", 1)[0], int(path.rsplit(":", 1)[1])
        if n_eval % world:
            raise SystemExit(f"eval task {name}: {n_eval} rollouts per problem is not a multiple of {world} ranks")
        eval_sets.append((name, load_problems_jsonl(path)[: args.eval_limit], n_eval))
    chunks_per_epoch = len(problems) // args.chunk_problems

    def schedule(chunk):          # the same problems on every rank: deterministic in (seed, chunk)
        rng = random.Random(f"{args.seed}:{chunk // chunks_per_epoch}")
        order = list(range(len(problems))); rng.shuffle(order)
        k = chunk % chunks_per_epoch
        return [problems[i] for i in order[k * args.chunk_problems:(k + 1) * args.chunk_problems]]

    def evaluate(step, only_missing=False):
        t0 = time.time()
        for name, probs, n_eval in eval_sets:
            if not correction_config and only_missing and os.path.isdir(os.path.join(args.out, "eval32", f"step{step}", name)):
                continue          # finished before the preemption (11/13: flawed-s1c step 48 had eval but not eval18)
            if correction_config:
                from zma.exp03_judge_correction.rollout import summarize
                for arm in correction_config['eval_feedback_arms']:
                    task_name = name + '_' + arm
                    dest = os.path.join(args.out, 'eval32', f'step{step}', task_name)
                    records = correction_pipeline.run(probs, f'eval_{step}_{name}', n_eval,
                                                      10000, arm, evaluation=True)
                    def save_eval():
                        if rank != 0:
                            return
                        write_shards(records, os.path.dirname(dest), task_name, world,
                                     extra_keys=('correction_fallback',))
                        summary = summarize(records)
                        with open(os.path.join(dest, 'correction_summary.json'), 'w') as f:
                            json.dump(summary, f, indent=2)
                        log(rank, f'[correction eval {step}/{task_name}] {summary}')
                        if args.upload and not s3cp(dest, f'{args.upload}/eval32/step{step}/{task_name}', recursive=True):
                            raise RuntimeError('Correction evaluation upload failed')
                    correction_pipeline.collective(save_eval)
                continue
            local = sample(llm, tok, probs, n_eval // world, args.max_tokens, seed=10_000 + rank)
            recs = gather_samples(local, world)
            if rank == 0:
                d = os.path.join(args.out, "eval32", f"step{step}")
                write_shards(recs, d, name, world)
                n = sum(len(r["samples"]) for r in recs); ok = sum(s["answer_ok"] for r in recs for s in r["samples"])
                tr = sum(s["finish_reason"] == "length" for r in recs for s in r["samples"])
                log(rank, f"[eval step {step} / {name}] {len(recs)} problems x {n_eval}: acc {ok / n:.3f}, "
                          f"truncated {tr / n:.3f}, acc|finished {ok / max(1, n - tr):.3f}")
                if args.upload:
                    s3cp(os.path.join(d, name), f"{args.upload}/eval32/step{step}/{name}", recursive=True)
        dist.barrier()
        log(rank, f"eval done in {(time.time() - t0) / 60:.1f} min")

    def save_ckpt(step):
        sd = {}
        for n_, p_ in policy.named_parameters():                 # collective all-gather, kept on rank 0 only
            full = full_param(p_, dev)
            if rank == 0:
                sd[n_] = full.detach().cpu()
            del full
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
                # run registry (shared by every job of this run, in any queue): which job holds the newest checkpoint
                info = json.dumps({"job": os.path.basename(args.upload.rstrip("/")), "step": step,
                                   "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
                subprocess.run(["bash", "-c", f"echo '{info}' | aws s3 cp - {S3_EG}/runs/{run_tag}/latest.json --only-show-errors"], check=False)
            log(rank, f"saved checkpoint step {step}")
        del sd
        dist.barrier()

    def snapshot(step, recs):
        if rank == 0:
            d = os.path.join(args.out, "train_rollouts", f"step{step}")
            write_shards(recs, d, "train", world, extra_keys=("process_ok", "process_ok_true", "errors", "label", "label_true",
                                                             "label_src", "reward", "adv", "gen_step", "masked",
                                                             "zma_reward", "zma_verdict", "zma_cache_key",
                                                             "zma_original_reward", "zma_donor_sample_idx", "correction_fallback"))
            if args.upload:
                s3cp(os.path.join(d, "train"), f"{args.upload}/train_rollouts/step{step}/train", recursive=True)
        dist.barrier()

    def logp_all(keys, groups, grad=False):
        """Per-rollout log-probs (and entropies) of the current policy; every rank gets the full dict."""
        full_len = lambda k: len(groups[k[0]]["rec"]["prompt_ids"]) + len(groups[k[0]]["rec"]["samples"][k[1]]["response_ids"])  # noqa: E731
        mine = assign_to_ranks(keys, world, full_len)[rank]
        local = {}
        with torch.no_grad():
            for key in mine:
                k = min(keys, key=full_len) if key is None else key
                g = groups[k[0]]; s = g["rec"]["samples"][k[1]]
                ids = torch.tensor([g["rec"]["prompt_ids"] + s["response_ids"]], device=dev)
                lp, _ = policy(ids, len(g["rec"]["prompt_ids"]))
                if key is not None:
                    local[key] = lp.float().cpu()
        allp = [None] * world
        dist.all_gather_object(allp, local)
        out = {}
        for d in allp:
            out.update(d)
        return out

    def save_chunk(chunk, recs, rank):
        """Persist atomically before judging/updating; publish errors to all ranks."""
        error = [None]
        if rank == 0:
            try:
                d = os.path.join(args.out, "chunks"); os.makedirs(d, exist_ok=True)
                f = os.path.join(d, f"c{chunk}.jsonl.gz")
                with gzip.open(f + '.tmp', "wt") as fh:
                    for rec in recs:
                        fh.write(json.dumps(rec) + "\n")
                os.replace(f + '.tmp', f)
                if args.upload and not s3cp(f, f"{args.upload}/chunks/c{chunk}.jsonl.gz"):
                    raise RuntimeError(f"could not upload chunk {chunk}")
            except Exception as exc:
                error[0] = type(exc).__name__ + ': ' + str(exc)
        dist.broadcast_object_list(error, src=0)
        if error[0]:
            raise RuntimeError(error[0])

    def load_chunk(chunk, rank):
        """Restore saved phases from the existing chunks/ recovery chain."""
        obj = [None]
        error = [None]
        if rank == 0:
            try:
                f = os.path.join(args.out, "chunks", f"c{chunk}.jsonl.gz")
                if not os.path.exists(f) and args.upload:
                    os.makedirs(os.path.dirname(f), exist_ok=True)
                    # For correction, distinguish absent state from inaccessible S3.
                    if correction_config:
                        bucket, prefix = args.upload.removeprefix('s3://').split('/', 1)
                        key = prefix.rstrip('/') + f'/chunks/c{chunk}.jsonl.gz'
                        result = subprocess.run(['aws', 's3api', 'list-objects-v2', '--bucket', bucket,
                                                 '--prefix', key, '--max-keys', '1', '--output', 'json'],
                                                capture_output=True, text=True)
                        if result.returncode:
                            raise RuntimeError('Cannot list correction recovery state: ' + result.stderr)
                        if any(item['Key'] == key for item in json.loads(result.stdout).get('Contents', [])):
                            if not s3cp(f"{args.upload}/chunks/c{chunk}.jsonl.gz", f):
                                raise RuntimeError('Cannot restore correction stage')
                    else:
                        s3cp(f"{args.upload}/chunks/c{chunk}.jsonl.gz", f)
                if os.path.exists(f):
                    with gzip.open(f, "rt") as fh:
                        obj[0] = [json.loads(l) for l in fh if l.strip()]
            except Exception as exc:
                if correction_config:
                    error[0] = type(exc).__name__ + ': ' + str(exc)
                else:
                    log(rank, f"chunk {chunk}: saved rollouts unreadable ({exc}); resampling")
                    obj[0] = None
        dist.broadcast_object_list(error, src=0)
        if error[0]:
            raise RuntimeError(error[0])
        dist.broadcast_object_list(obj, src=0)
        return obj[0]

    correction_pipeline = None
    if correction_config:
        from zma.exp03_judge_correction.rollout import Pipeline
        correction_pipeline = Pipeline(correction_config, args, llm, tok, rank, world, dist,
                                       sample, gather_samples, load_chunk, save_chunk, judge_chunk, run_tag)

    metrics_path = os.path.join(args.out, "metrics.jsonl")
    sync_dir = os.path.join(args.out, "_sync")
    rng_reward = random.Random(args.seed * 7 + 1)
    for _ in range(args.start_step):            # keep the random-reward stream aligned with an uninterrupted run
        rng_reward.random()
    idle_streak = 0
    step = args.start_step
    if (step and args.eval_every and step % args.eval_every == 0
            and any(not os.path.isdir(os.path.join(args.out, "eval32", f"step{step}", name)) for name, _, _ in eval_sets)):
        log(rank, f"resumed at step {step}: part of its evaluation is missing (preempted during eval), running it now")
        evaluate(step, only_missing=True)
    if args.eval_at_start and step == 0 and not args.resume_from:
        evaluate(0)
        llm.sleep()
    chunk = step // args.steps_per_chunk
    while step < args.steps:
        t_chunk = time.time()
        # 1. weights -> vLLM (the initial model is already loaded at step 0 / resume)
        t_sync = sync_weights(policy, llm, tied, args.model, sync_dir, rank, world, step, dev) if step > args.start_step or llm.asleep else 0.0
        # 2. sample the chunk -- or, for judged rules, reload the chunk saved before a preemption so that the judge work
        #    already done for it (task <run>_c<chunk>, claims and verdicts) is reused instead of redone
        t0 = time.time()
        recs = load_chunk(chunk, rank) if judged else None
        fresh = recs is None
        if fresh:
            probs = schedule(chunk)
            if correction_pipeline:
                recs = correction_pipeline.run(probs, f'train_{chunk}', args.group_size,
                                               args.seed * 100 + 1000 * chunk,
                                               correction_config['feedback_arm'])
            else:
                local = sample(llm, tok, probs, n_per_rank, args.max_tokens, seed=args.seed * 100 + rank + 1000 * chunk)
                recs = gather_samples(local, world)
            if judged:
                save_chunk(chunk, recs, rank)
        else:
            log(rank, f"chunk {chunk}: reloaded the {sum(len(r['samples']) for r in recs)} rollouts saved before the restart")
        if correction_pipeline and any(r.get('correction', {}).get('manifest_hash') != correction_pipeline.signature for r in recs):
            raise RuntimeError('Saved correction rollout/config mismatch')
        t_gen = time.time() - t0
        if step < args.start_step + 2 * args.steps_per_chunk:
            free_gib("after generation")
        llm.sleep()                                   # GPU to the judge wait + FSDP step; sync_weights wakes it before the next generation
        if args.vllm_sleep and step < args.start_step + 2 * args.steps_per_chunk:
            free_gib("after vLLM sleep")
        n_roll = sum(len(rec["samples"]) for rec in recs)
        acc_batch = sum(s["answer_ok"] for rec in recs for s in rec["samples"]) / n_roll
        trunc_batch = sum(s["finish_reason"] == "length" for rec in recs for s in rec["samples"]) / n_roll
        # 3. judge (judged rules), rewards, advantages: identical on every rank (same records, same rng sequence)
        t0 = time.time(); jstats = {}
        if correction_config:
            from zma.exp03_judge_correction.rollout import summarize
            jstats = {'correction_' + k: v for k, v in summarize(recs).items()}
        elif zma_config:
            supplied = None
            if zma_config.get("judge_api", {}).get("backend") == "s3":
                supplied = judge_chunk(recs, problem_text, args, f"{run_tag}_c{chunk}", rank, fresh=fresh)
                if supplied == "WAIT":
                    if step > args.start_step and not os.path.isdir(os.path.join(args.out, f"ckpt_step{step}")):
                        save_ckpt(step)
                    if rank == 0 and args.upload:
                        s3cp(metrics_path, f"{args.upload}/metrics.jsonl")
                    dist.barrier()
                    dist.destroy_process_group()
                    sys.exit(0)
            # Only rank 0 calls the API. Broadcast failures as well as results so peers do not hang.
            payload = [None]
            if rank == 0:
                try:
                    from zma.runtime import Experiment
                    experiment = Experiment(zma_config, os.path.join(args.out, "zma"), supplied=supplied)
                    stats = experiment.score_records(recs, problem_text, f"{run_tag}_c{chunk}")
                    if args.upload:
                        s3cp(os.path.join(args.out, "zma"), f"{args.upload}/zma", recursive=True)
                    payload[0] = {"records": recs, "stats": stats}
                except Exception as exc:
                    payload[0] = {"fatal": type(exc).__name__ + ": " + str(exc)}
            dist.broadcast_object_list(payload, src=0)
            if "fatal" in payload[0]:
                raise RuntimeError("ZMA scoring failed: " + payload[0]["fatal"])
            recs, jstats = payload[0]["records"], payload[0]["stats"]
            jstats["sec_judge"] = round(time.time() - t0, 1)
        elif judged:
            task = f"{run_tag}_c{chunk}"          # deterministic: a restarted run finds its own judge task and verdicts
            verd = judge_chunk(recs, problem_text, args, task, rank, fresh=fresh)
            if verd == "WAIT":
                if step > args.start_step and not os.path.isdir(os.path.join(args.out, f"ckpt_step{step}")):
                    save_ckpt(step)       # normally present (ckpt_every == steps_per_chunk); the resume point of the next job
                if rank == 0 and args.upload:
                    s3cp(metrics_path, f"{args.upload}/metrics.jsonl")
                dist.barrier()
                dist.destroy_process_group()
                sys.exit(0)
            for rec in recs:
                for s in rec["samples"]:
                    v = verd.get(f"{rec['id']}|{s['sample_idx']}")
                    if s["answer_ok"] or (args.rule == "partial" and has_answer(s)):
                        s["process_ok"] = None if v is None else v["process_ok"]
                        s["errors"] = [] if v is None else v["errors"]
            labs = [label_of(s) for rec in recs for s in rec["samples"]]
            jstats = {"n_GC": labs.count("GC"), "n_SC": labs.count("SC"), "n_UNK": labs.count("UNK"), "n_IC": labs.count("IC"),
                      "sec_judge": round(time.time() - t0, 1)}
            if args.rule == "partial":
                fe = [(s["answer_ok"], first_error(s)) for rec in recs for s in rec["samples"] if has_answer(s)]
                for ok, tag in ((True, "C"), (False, "I")):
                    for e in ("C0", "E1", "E2", "E3", "E4", "E5", "E6", "NOVEL"):
                        jstats[f"n_{tag}_{e}"] = sum(1 for o, x in fe if o == ok and x == e)
        groups, n_all_ok, n_all_bad, n_novar, n_masked, n_shuf, n_changed, n_kl_only = [], 0, 0, 0, 0, 0, 0, 0
        for rec_pos, rec in enumerate(recs):
            if args.shuffle_gate:
                for s_ in rec["samples"]:
                    s_["label_true"] = label_of(s_)
                ok_, ch_ = shuffle_gate(rec["samples"], random.Random(f"{args.seed}:{chunk}:{rec['id']}:shuffle"))
                n_shuf += ok_; n_changed += ch_
            r = ([None] * len(rec['samples']) if correction_config and rec['correction']['skip_reason'] else
                 [s["zma_reward"] for s in rec["samples"]] if zma_config else
                 rewards_for(args.rule, rec["samples"], rng_reward, args.alpha, args.beta, W, args.sc_reward))
            masked = args.unk_policy == "mask-group" and any(x is None for x in r)
            adv, sd = advantages(r, args.adv_norm)
            if masked:
                adv, sd = [None] * len(r), 0.0; n_masked += 1
            for s, rr, a in zip(rec["samples"], r, adv):
                s["label"] = label_of(s) if judged and not zma_config and not correction_config else ("C" if s["answer_ok"] else "I"); s["reward"] = rr; s["adv"] = a
                s["gen_step"] = step; s["masked"] = masked
            if sd == 0:
                n_all_ok += all(s["answer_ok"] for s in rec["samples"]); n_all_bad += not any(s["answer_ok"] for s in rec["samples"])
                n_novar += 1
                if args.kl > 0 and not masked:
                    # zero policy-gradient signal, but the KL term still moves the parameters (PLAN_N 4.4): keep the group
                    # with advantage 0 so its tokens enter the KL part of the loss
                    for s in rec["samples"]:
                        s["adv"] = 0.0
                    groups.append({"rec": rec, "rewards": r, "adv": [0.0] * len(r), "pg": False, "pos": rec_pos}); n_kl_only += 1
                continue
            groups.append({"rec": rec, "rewards": r, "adv": adv, "pg": True, "pos": rec_pos})
        pg_groups = sum(g["pg"] for g in groups)
        jstats.update({"n_masked_groups": n_masked, "pg_active_groups": pg_groups, "kl_only_groups": n_kl_only})
        if args.shuffle_gate:
            jstats.update({"shuffleable_groups": n_shuf, "labels_changed": n_changed})
        if args.snapshot_every and (step // args.snapshot_every) != ((step + args.steps_per_chunk) // args.snapshot_every):
            snapshot(step + args.steps_per_chunk, recs)
        if not groups:
            idle_streak += args.steps_per_chunk
            log(rank, f"chunk {chunk} (steps {step + 1}..{step + args.steps_per_chunk}): no usable group "
                      f"(all-correct {n_all_ok}, all-wrong {n_all_bad}); no update")
            m = {"step": step + args.steps_per_chunk, "rule": args.rule, "sampled_problems": len(recs), "groups": 0,
                 "all_correct": n_all_ok, "all_wrong": n_all_bad, "batch_acc": round(acc_batch, 4),
                 "batch_trunc": round(trunc_batch, 4), **jstats, "sec_sync": round(t_sync, 1), "sec_gen": round(t_gen, 1),
                 "sec": round(time.time() - t_chunk, 1)}
            if rank == 0:
                with open(metrics_path, "a") as f:
                    f.write(json.dumps(m) + "\n")
            log(rank, json.dumps(m))
            step += args.steps_per_chunk; chunk += 1
        else:
            idle_streak = 0
            # 4. old log-probs (only needed for several updates per chunk), then the minibatch steps
            all_keys = [(gi, si) for gi, g in enumerate(groups) for si in range(len(g["rec"]["samples"])) if g["adv"][si] is not None]
            old = logp_all(all_keys, groups) if args.steps_per_chunk > 1 else None
            order = list(range(len(groups))); random.Random(f"{args.seed}:{chunk}").shuffle(order)
            per_step = max(1, min(args.problems_per_step, len(groups)))
            for j in range(args.steps_per_chunk):
                t0 = time.time()
                if args.minibatch == "fixed":
                    B = args.problems_per_step
                    gidx = [gi for gi, g in enumerate(groups) if j * B <= g["pos"] < (j + 1) * B]   # each rollout used once
                else:
                    gidx = [order[(j * per_step + i) % len(order)] for i in range(per_step)]   # cycles if the chunk is short
                lr = args.lr * min(1.0, (step + 1) / args.warmup_steps) if args.warmup_steps else args.lr
                for pg in opt.param_groups:
                    pg["lr"] = lr
                keys = [(gi, si) for gi in gidx for si in range(len(groups[gi]["rec"]["samples"])) if groups[gi]["adv"][si] is not None]
                if not keys:
                    # a fixed minibatch whose groups all have zero signal: no gradient at all, so no optimizer step (PLAN_N 4.4)
                    step += 1
                    m = {"step": step, "chunk": chunk, "lr": lr, "rule": args.rule, "sampled_problems": len(recs),
                         "usable_groups": len(groups), "groups": 0, "rollouts": 0, "tokens": 0, "all_correct": n_all_ok,
                         "all_wrong": n_all_bad, "batch_acc": round(acc_batch, 4), "batch_trunc": round(trunc_batch, 4),
                         "pg_active": False, "kl_active": False, **jstats, "sec_sync": round(t_sync, 1), "sec_gen": round(t_gen, 1),
                         "sec_train": round(time.time() - t0, 1)}
                    log(rank, json.dumps(m))
                    if rank == 0:
                        with open(metrics_path, "a") as f:
                            f.write(json.dumps(m) + "\n")
                    continue
                n_tok = {k: len(groups[k[0]]["rec"]["samples"][k[1]]["response_ids"]) for k in keys}
                full_len = lambda k: len(groups[k[0]]["rec"]["prompt_ids"]) + n_tok[k]   # noqa: E731
                total_tokens = sum(n_tok.values())
                # PLAN_N 4.2: "fixed" divides by the constant B*G*L_max, so a step's gradient does not depend on how many
                # tokens its rollouts happened to have; "tokens" (legacy, sections 6-8) is the mean over trained tokens
                denom = total_tokens if args.loss_denom == "tokens" else args.problems_per_step * args.group_size * args.max_tokens
                mine = assign_to_ranks(keys, world, full_len)[rank]
                acc = torch.zeros(7, device=dev, dtype=torch.float64)   # loss, entropy, tokens, tokens adv>0, clipped, kl_old, kl_ref
                for key in mine:
                    dummy = key is None
                    k = min(keys, key=full_len) if dummy else key
                    g = groups[k[0]]; s = g["rec"]["samples"][k[1]]
                    ids = torch.tensor([g["rec"]["prompt_ids"] + s["response_ids"]], device=dev)
                    logp, ent = policy(ids, len(g["rec"]["prompt_ids"]))
                    adv = g["adv"][k[1]]
                    kl_ref = torch.zeros((), device=dev)
                    if ref is not None:
                        with torch.no_grad():
                            ref_lp, _ = ref(ids, len(g["rec"]["prompt_ids"]))
                        d_ref = (ref_lp.float() - logp.float()).clamp(-20.0, 20.0)   # clamp only guards exp() overflow
                        kl_ref_tok = torch.exp(d_ref) - d_ref - 1                  # k3 estimator, per token, >= 0
                        kl_ref = kl_ref_tok.detach().sum().double()
                    if old is None:
                        ratio = torch.exp(logp - logp.detach())              # == 1: single on-policy update
                        tok_loss = -adv * ratio
                        clipped = torch.zeros((), device=dev); kl = torch.zeros((), device=dev)
                    else:
                        o = old[k].to(dev)
                        ratio = torch.exp(logp - o)
                        pg1 = -adv * ratio
                        pg2 = -adv * torch.clamp(ratio, 1 - args.clip, 1 + args.clip)
                        tok_loss = torch.maximum(pg1, pg2)
                        with torch.no_grad():
                            clipped = (pg2 > pg1).sum().double(); d_ = o - logp.detach(); kl = (torch.exp(d_) - d_ - 1).sum().double()
                    if ref is not None:
                        tok_loss = tok_loss + args.kl * kl_ref_tok
                    scale = 0.0 if dummy else world / denom
                    (tok_loss.sum() * scale).backward()
                    if not dummy:
                        with torch.no_grad():
                            n = float(logp.numel())
                            acc += torch.tensor([tok_loss.detach().sum().item(), ent.sum().item(), n, n if adv > 0 else 0.0,
                                                 float(clipped), float(kl), float(kl_ref)], device=dev, dtype=torch.float64)
                gn = clip_grads()
                peak_gib = torch.cuda.max_memory_allocated() / 2**30; torch.cuda.reset_peak_memory_stats()
                opt.step(); opt.zero_grad(set_to_none=True)
                dist.all_reduce(acc)
                tok_total = acc[2].item()
                step += 1
                m = {"step": step, "chunk": chunk, "lr": lr, "rule": args.rule, "sampled_problems": len(recs),
                     "usable_groups": len(groups), "groups": len(gidx), "all_correct": n_all_ok, "all_wrong": n_all_bad,
                     "rollouts": len(keys), "tokens": int(tok_total), "batch_acc": round(acc_batch, 4),
                     "batch_trunc": round(trunc_batch, 4),
                     "mean_reward": round(sum(r for gi in gidx for r in groups[gi]["rewards"] if r is not None) / max(1, len(keys)), 4),
                     "loss": acc[0].item() / tok_total, "entropy": acc[1].item() / tok_total,
                     "pos_adv_token_frac": acc[3].item() / tok_total, "clip_frac": acc[4].item() / tok_total,
                     "kl_old": acc[5].item() / tok_total, "kl_ref": acc[6].item() / tok_total, "grad_norm": float(gn),
                     "peak_gib": round(peak_gib, 1), "loss_denom": denom,
                     "pg_active": any(groups[gi]["pg"] for gi in gidx), "kl_active": ref is not None, **jstats,
                     "sec_sync": round(t_sync, 1), "sec_gen": round(t_gen, 1), "sec_train": round(time.time() - t0, 1)}
                log(rank, json.dumps(m))
                if rank == 0:
                    with open(metrics_path, "a") as f:
                        f.write(json.dumps(m) + "\n")
            chunk += 1
            del old
        if rank == 0 and args.upload:
            s3cp(metrics_path, f"{args.upload}/metrics.jsonl")
        stop_idle = args.stop_after_idle and idle_streak >= args.stop_after_idle
        if stop_idle:
            log(rank, f"{idle_streak} consecutive steps without a usable group: the reward has no variance left; stopping")
        last = step >= args.steps or stop_idle
        crossed = lambda every: every and (step // every) != ((step - args.steps_per_chunk) // every)   # noqa: E731
        if crossed(args.ckpt_every) or last:
            save_ckpt(step)
        if crossed(args.eval_every) or last:
            sync_weights(policy, llm, tied, args.model, sync_dir, rank, world, step, dev)
            evaluate(step)
            llm.sleep()
        if stop_idle:
            break
    if rank == 0 and args.upload:
        if os.path.exists(metrics_path):
            s3cp(metrics_path, f"{args.upload}/metrics.jsonl")
        subprocess.run(["bash", "-c", f"date -u +%FT%TZ | aws s3 cp - {args.upload}/TRAIN_DONE --only-show-errors"], check=False)
        subprocess.run(["bash", "-c", f"date -u +%FT%TZ | aws s3 cp - {S3_EG}/runs/{run_tag}/DONE --only-show-errors"], check=False)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
