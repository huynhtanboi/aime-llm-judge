"""Phase 2 of the RL algorithm: GRPO on the fixed rollout buffer, FSDP2 over the GPUs of one node.

    torchrun --nproc_per_node 8 rl/train_grpo.py --model /tmp/aime/models/Qwen3.5-9B \
        --rollouts '/tmp/aime/rollouts/train/*.jsonl.gz' --setting C --out /tmp/aime/train

Buffer: every rollout of rl/rollout.py gets a label (IC / AC, or GC / SC when --labels gives judge verdicts) and a
reward from common.SETTINGS[setting]; rollouts the setting excludes are dropped; groups whose remaining rewards are
all equal are skipped (zero GRPO advantage). Advantage = (r - group mean) / (group std + 1e-6).

Old (behaviour) log-probs are recomputed once with the initial model before the first update, so the first step's
importance ratios are 1 up to kernel noise (logged as ratio_max_dev). Loss: PPO-clip surrogate, token-mean over the
global batch, no KL term (the k3 KL to the initial policy is logged). The buffer is never refreshed; each epoch
reshuffles its groups.

Checkpoints (end of each epoch) are written in the original HF layout: the original safetensors shards with the
language-model tensors replaced, so vLLM loads them like the base model (vision and MTP weights stay original).
"""
import argparse
import glob
import json
import math
import os
import random
import shutil
import sys
import time
from collections import Counter

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import SETTINGS, outcome_label, read_jsonl_gz  # noqa: E402


# ---------------------------------------------------------------------------
# Buffer and schedule (pure Python; unit-tested on CPU)
# ---------------------------------------------------------------------------

def read_groups(paths):
    """Merge the rollout shards of one or several runs into one record per problem (samples concatenated).

    Runs that extend an earlier buffer are generated with rollout.py --sample-offset, so sample_idx stays unique
    within a problem and judge labels keyed by (id, sample_idx) remain unambiguous.
    """
    merged = {}
    for path in sorted(paths):
        for rec in read_jsonl_gz(path):
            g = merged.setdefault(rec["id"], {"id": rec["id"], "prompt_ids": rec["prompt_ids"], "samples": []})
            if g["prompt_ids"] != rec["prompt_ids"]:
                raise ValueError(f"{rec['id']}: prompt differs between runs")
            seen = {s["sample_idx"] for s in g["samples"]}
            dup = [s["sample_idx"] for s in rec["samples"] if s["sample_idx"] in seen]
            if dup:
                raise ValueError(f"{rec['id']}: duplicate sample_idx {dup[:3]} across runs (use --sample-offset)")
            g["samples"] += rec["samples"]
    return [merged[k] for k in sorted(merged)]


def load_buffer(paths, setting, labels=None, paired=False, pair_seed=0, exclude_truncated=False):
    """Groups with non-zero reward variance: {id, prompt_ids, seqs: [{sample_idx, response_ids, reward, label, adv}]}.

    paired: the matched A/B/C design. Only groups that contain GC, SC and IC rollouts are used, and every arm gets the
    same number of positives per group, k = min(#GC, #SC): A keeps k GC, B keeps k SC, C keeps k drawn from GC+SC.
    The subsets are drawn with a per-group RNG seeded by pair_seed, so the arms differ only in which positives they
    reward (and share the same IC negatives). An / Bn keep the same k positives as A / B and additionally keep the
    other class's k rollouts as reward-0 negatives (SC for An, GC for Bn), so the correct-but-flawed vs correct-and-
    clean contrast is explicit rather than just absent.

    exclude_truncated: rollouts cut off at the length limit take no part in training (instead of counting as IC),
    so the only negatives are finished-but-wrong rollouts and the reward carries no "finish your answer" signal.
    """
    if setting not in SETTINGS:
        raise ValueError(f"unknown setting {setting}")
    if (setting != "C" or paired) and not labels:
        raise ValueError(f"setting {setting}{' paired' if paired else ''} needs judge labels (--labels)")
    reward_of = SETTINGS[setting]
    groups, stats = [], Counter()
    for rec in read_groups(paths):
        labelled = []
        for s in rec["samples"]:
            if exclude_truncated and s.get("finish_reason") != "stop":
                stats["truncated_excluded"] += 1
                continue
            process_ok = labels.get((rec["id"], s["sample_idx"])) if labels else None
            label = outcome_label(s["answer_ok"], process_ok)
            stats["label_" + label] += 1
            if s["response_ids"]:
                labelled.append((label, s))
        if paired:
            by = {lab: [s for l, s in labelled if l == lab] for lab in ("GC", "SC", "IC")}
            k = min(len(by["GC"]), len(by["SC"]))
            if k == 0 or not by["IC"]:
                stats["groups_skipped"] += 1
                continue
            rng = random.Random(f"{pair_seed}:{rec['id']}")
            gc = sorted(rng.sample(by["GC"], k), key=lambda s: s["sample_idx"])
            sc = sorted(rng.sample(by["SC"], k), key=lambda s: s["sample_idx"])
            pos = {"A": gc, "B": sc, "An": gc, "Bn": sc,
                   "C": sorted(rng.sample(gc + sc, k), key=lambda s: s["sample_idx"])}[setting]
            keep = {s["sample_idx"] for s in pos} | {s["sample_idx"] for s in by["IC"]}
            if setting in ("An", "Bn"):           # the other correct class stays, as reward-0 negatives
                keep |= {s["sample_idx"] for s in gc + sc}
            labelled = [(l, s) for l, s in labelled if s["sample_idx"] in keep]
            stats["pairs_k"] += k
        seqs = []
        for label, s in labelled:
            reward = reward_of.get(label)
            if reward is None:
                continue
            seqs.append({"sample_idx": s["sample_idx"], "response_ids": s["response_ids"], "reward": reward,
                         "label": label})
        rewards = [x["reward"] for x in seqs]
        if len(set(rewards)) < 2:
            stats["groups_skipped"] += 1
            continue
        mean = sum(rewards) / len(rewards)
        std = (sum((r - mean) ** 2 for r in rewards) / len(rewards)) ** 0.5
        for x in seqs:
            x["adv"] = (x["reward"] - mean) / (std + 1e-6)
        groups.append({"id": rec["id"], "prompt_ids": rec["prompt_ids"], "seqs": seqs})
        stats["groups_used"] += 1
        stats["seqs_used"] += len(seqs)
        stats["positives_used"] += sum(1 for x in seqs if x["reward"] > 0)
    groups.sort(key=lambda g: g["id"])
    return groups, dict(stats)


def build_schedule(n_groups, epochs, groups_per_step, seed):
    """[(epoch, [group indices])]: each epoch reshuffles all groups and cuts them into steps."""
    steps = []
    for ep in range(epochs):
        order = list(range(n_groups))
        random.Random(seed * 1000 + ep).shuffle(order)
        steps += [(ep, order[i:i + groups_per_step]) for i in range(0, n_groups, groups_per_step)]
    return steps


def assign_to_ranks(items, world, length):
    """Split items over ranks with equal counts (+ padding with None) and balanced total length (snake order)."""
    items = sorted(items, key=length, reverse=True)
    per_rank = [[] for _ in range(world)]
    for i, it in enumerate(items):
        rnd, pos = divmod(i, world)
        per_rank[pos if rnd % 2 == 0 else world - 1 - pos].append(it)
    m = max(len(p) for p in per_rank)
    for p in per_rank:
        p += [None] * (m - len(p))
    return per_rank


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

def _chunk_logp(h, w, targets):
    logits = (h @ w.t()).float()
    logz = torch.logsumexp(logits, dim=-1)
    logp = logits.gather(-1, targets[:, None]).squeeze(-1) - logz
    with torch.no_grad():
        entropy = logz - (torch.softmax(logits, dim=-1) * logits).sum(-1)
    return logp, entropy


class Policy(nn.Module):
    """Text decoder + LM head of the HF model; returns per-token log-probs (and entropies) of the response."""

    def __init__(self, text_model, lm_head, chunk=1024):
        super().__init__()
        self.text_model, self.lm_head, self.chunk = text_model, lm_head, chunk

    def forward(self, input_ids, n_prompt):
        h = self.text_model(input_ids=input_ids, use_cache=False).last_hidden_state[0, n_prompt - 1:-1]
        targets = input_ids[0, n_prompt:]
        w = self.lm_head.weight
        logps, ents = [], []
        for i in range(0, h.shape[0], self.chunk):
            args = (h[i:i + self.chunk], w, targets[i:i + self.chunk])
            lp, ent = (checkpoint(_chunk_logp, *args, use_reentrant=False) if torch.is_grad_enabled()
                       else _chunk_logp(*args))
            logps.append(lp)
            ents.append(ent)
        return torch.cat(logps), torch.cat(ents)


def build_policy(model_dir, device, chunk):
    import transformers
    cfg = transformers.AutoConfig.from_pretrained(model_dir)
    cls = getattr(transformers, cfg.architectures[0])            # Qwen3_5ForConditionalGeneration
    full = cls.from_pretrained(model_dir, dtype=torch.float32, attn_implementation="sdpa")
    text_model, lm_head = full.model.language_model, full.lm_head
    del full.model.visual                                          # unused for text; saved from the original files
    text_model.config.use_cache = False
    text_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    text_model.train()
    if torch.cuda.get_device_capability(device)[0] < 9:
        # the image's causal-conv1d build targets sm90 only; fall back to the torch conv on older GPUs
        for m in text_model.modules():
            if hasattr(m, "causal_conv1d_fn"):
                m.causal_conv1d_fn = None
    tied = lm_head.weight is text_model.embed_tokens.weight
    return Policy(text_model, lm_head, chunk), tied


def checkpoint_name(param_name):
    """Policy parameter name -> key in the original HF checkpoint."""
    if param_name.startswith("text_model."):
        return "model.language_model." + param_name[len("text_model."):]
    if param_name == "lm_head.weight":
        return "lm_head.weight"
    raise KeyError(param_name)


def write_hf_checkpoint(trained, src_dir, out_dir):
    """Copy src_dir to out_dir, replacing every tensor present in `trained` (dict ckpt key -> tensor)."""
    from safetensors import safe_open
    from safetensors.torch import save_file
    os.makedirs(out_dir, exist_ok=True)
    index = json.load(open(os.path.join(src_dir, "model.safetensors.index.json")))["weight_map"]
    lang = [k for k in index if k.startswith("model.language_model.") or k == "lm_head.weight"]
    missing = [k for k in lang if k not in trained]
    unknown = [k for k in trained if k not in index]
    if missing:
        raise KeyError(f"{len(missing)} language-model tensors not trained, e.g. {missing[:3]}")
    replaced = 0
    for shard in sorted(set(index.values())):
        tensors = {}
        with safe_open(os.path.join(src_dir, shard), framework="pt") as f:
            for key in f.keys():
                orig = f.get_tensor(key)
                if key in trained:
                    new = trained[key]
                    if tuple(new.shape) != tuple(orig.shape):
                        raise ValueError(f"shape mismatch for {key}: {tuple(new.shape)} vs {tuple(orig.shape)}")
                    tensors[key] = new.to(orig.dtype).contiguous()
                    replaced += 1
                else:
                    tensors[key] = orig
        save_file(tensors, os.path.join(out_dir, shard), metadata={"format": "pt"})
    for name in os.listdir(src_dir):
        if not name.endswith(".safetensors") and os.path.isfile(os.path.join(src_dir, name)):
            shutil.copy2(os.path.join(src_dir, name), os.path.join(out_dir, name))
    return replaced, unknown


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def log(rank, *a):
    if rank == 0:
        print(time.strftime("%H:%M:%S"), *a, flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--rollouts", required=True, help="glob of rollout shards (train task)")
    ap.add_argument("--setting", default="C", choices=sorted(SETTINGS))
    ap.add_argument("--labels", default=None, help="judge jsonl {id, sample_idx, process_ok}; several files comma-separated")
    ap.add_argument("--paired", action="store_true", help="matched design: groups with GC, SC and IC; k=min(#GC,#SC) positives per arm")
    ap.add_argument("--pair-seed", type=int, default=0, help="seed of the per-group positive subsampling (same across arms)")
    ap.add_argument("--exclude-truncated", action="store_true", help="length-truncated rollouts take no part (not IC)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--groups-per-step", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-6)
    ap.add_argument("--warmup-steps", type=int, default=0)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--clip-low", type=float, default=0.2)
    ap.add_argument("--clip-high", type=float, default=0.2)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--max-steps", type=int, default=None, help="stop early (smoke tests)")
    ap.add_argument("--save-epochs", default="all", help="'all', 'last' or comma-separated epoch numbers (1-based)")
    ap.add_argument("--chunk", type=int, default=1024, help="tokens per LM-head chunk")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    local = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local)
    dev = torch.device("cuda", local)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.manual_seed(args.seed)
    os.makedirs(args.out, exist_ok=True)

    labels = None
    if args.labels:
        labels = {}
        for path in args.labels.split(","):
            with open(path) as f:
                for line in f:
                    r = json.loads(line)
                    if r.get("judge_error"):
                        continue          # unjudged: stays AC, which settings A/B exclude and paired mode ignores
                    labels[(r["id"], r["sample_idx"])] = bool(r["process_ok"])
    groups, stats = load_buffer(glob.glob(args.rollouts), args.setting, labels, args.paired, args.pair_seed,
                                args.exclude_truncated)
    log(rank, f"buffer: {stats}")
    if not groups:
        raise SystemExit("no usable groups")
    seqs = [(gi, si) for gi, g in enumerate(groups) for si in range(len(g["seqs"]))]
    n_tok = {(gi, si): len(groups[gi]["seqs"][si]["response_ids"]) for gi, si in seqs}
    full_len = lambda k: len(groups[k[0]]["prompt_ids"]) + n_tok[k]   # noqa: E731

    def ids_of(key):
        g = groups[key[0]]
        return (torch.tensor([g["prompt_ids"] + g["seqs"][key[1]]["response_ids"]], device=dev),
                len(g["prompt_ids"]))

    # ----- model -----
    from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
    t0 = time.time()
    policy, tied = build_policy(args.model, dev, args.chunk)
    mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
    # fp32 master weights loaded on CPU; move one decoder layer at a time to the GPU and shard it there
    for layer in policy.text_model.layers:
        layer.to(dev)
        fully_shard(layer, mp_policy=mp)
    for mod in (policy.text_model.embed_tokens, policy.text_model.norm, policy.text_model.rotary_emb, policy.lm_head):
        mod.to(dev)
    fully_shard(policy, mp_policy=mp)
    log(rank, f"model ready in {time.time() - t0:.0f}s (tied lm_head: {tied}, params "
              f"{sum(p.numel() for p in policy.parameters()) / 1e9:.2f}B sharded over {world})")
    opt = torch.optim.AdamW([p for p in policy.parameters() if p.requires_grad], lr=args.lr, betas=(0.9, 0.999),
                            eps=1e-8, weight_decay=args.weight_decay)

    # ----- old log-probs of the initial policy (pass 0) -----
    t0 = time.time()
    old_dir = os.path.join(args.out, "_old_logp")
    os.makedirs(old_dir, exist_ok=True)
    mine = assign_to_ranks(seqs, world, full_len)[rank]
    local_old = {}
    with torch.no_grad():
        for key in mine:
            ids, n_prompt = ids_of(key if key is not None else min(seqs, key=full_len))
            lp, _ = policy(ids, n_prompt)
            if key is not None:
                local_old[key] = lp.float().cpu()
    torch.save(local_old, os.path.join(old_dir, f"rank{rank}.pt"))
    dist.barrier()
    old_logp = {}
    for r in range(world):
        old_logp.update(torch.load(os.path.join(old_dir, f"rank{r}.pt")))
    assert len(old_logp) == len(seqs)
    log(rank, f"old log-probs for {len(seqs)} rollouts in {time.time() - t0:.0f}s")

    # ----- GRPO steps -----
    schedule = build_schedule(len(groups), args.epochs, args.groups_per_step, args.seed)
    if args.max_steps:
        schedule = schedule[: args.max_steps]
    steps_per_epoch = math.ceil(len(groups) / args.groups_per_step)
    save_epochs = (set(range(1, args.epochs + 1)) if args.save_epochs == "all" else {args.epochs}
                   if args.save_epochs == "last" else {int(x) for x in args.save_epochs.split(",")})
    metrics_path = os.path.join(args.out, "metrics.jsonl")
    for step, (ep, gidx) in enumerate(schedule):
        t0 = time.time()
        lr = args.lr * min(1.0, (step + 1) / args.warmup_steps) if args.warmup_steps else args.lr
        for pg in opt.param_groups:
            pg["lr"] = lr
        keys = [(gi, si) for gi in gidx for si in range(len(groups[gi]["seqs"]))]
        total_tokens = sum(n_tok[k] for k in keys)
        mine = assign_to_ranks(keys, world, full_len)[rank]
        # sums over this rank's tokens: loss, clipped tokens, ratio, k3 KL, entropy, tokens, tokens with adv > 0
        acc = torch.zeros(7, device=dev, dtype=torch.float64)
        maxdev = torch.zeros((), device=dev, dtype=torch.float64)
        for key in mine:
            dummy = key is None       # padding so every rank runs the same number of FSDP forward/backward passes
            k = min(keys, key=full_len) if dummy else key
            ids, n_prompt = ids_of(k)
            logp, ent = policy(ids, n_prompt)
            old = old_logp[k].to(dev)
            adv = groups[k[0]]["seqs"][k[1]]["adv"]
            ratio = torch.exp(logp - old)
            pg1 = -adv * ratio
            pg2 = -adv * torch.clamp(ratio, 1 - args.clip_low, 1 + args.clip_high)
            tok_loss = torch.maximum(pg1, pg2)
            # token-mean over the global batch; FSDP averages gradients over ranks, hence the factor `world`
            scale = 0.0 if dummy else world / total_tokens
            (tok_loss.sum() * scale).backward()
            if dummy:
                continue
            with torch.no_grad():
                r = ratio.detach()
                d = old - logp.detach()
                n = float(r.numel())
                acc += torch.tensor([tok_loss.detach().sum().item(), (pg2 > pg1).sum().item(), r.sum().item(),
                                     (torch.exp(d) - d - 1).sum().item(), ent.sum().item(), n, n if adv > 0 else 0.0],
                                    device=dev, dtype=torch.float64)
                maxdev = torch.maximum(maxdev, (r - 1).abs().max().double())
        gn = torch.nn.utils.clip_grad_norm_([p for p in policy.parameters() if p.grad is not None], args.max_grad_norm)
        gn = gn.full_tensor() if hasattr(gn, "full_tensor") else gn
        opt.step()
        opt.zero_grad(set_to_none=True)
        dist.all_reduce(acc)
        dist.all_reduce(maxdev, op=dist.ReduceOp.MAX)
        tok = acc[5].item()
        m = {"step": step + 1, "epoch": ep + 1, "lr": lr, "groups": len(gidx), "rollouts": len(keys),
             "tokens": int(tok), "loss": acc[0].item() / tok, "clip_frac": acc[1].item() / tok,
             "ratio_mean": acc[2].item() / tok, "ratio_max_dev": maxdev.item(), "kl_k3": acc[3].item() / tok,
             "entropy": acc[4].item() / tok, "pos_adv_token_frac": acc[6].item() / tok, "grad_norm": float(gn),
             "sec": round(time.time() - t0, 1)}
        log(rank, json.dumps(m))
        if rank == 0:
            with open(metrics_path, "a") as f:
                f.write(json.dumps(m) + "\n")
        last_of_epoch = (step + 1) % steps_per_epoch == 0 or step + 1 == len(schedule)
        if last_of_epoch and (ep + 1 in save_epochs or step + 1 == len(schedule)):
            save(policy, args.model, os.path.join(args.out, f"ckpt_epoch{ep + 1}"), rank, tied,
                 {"step": step + 1, "epoch": ep + 1, "setting": args.setting, "args": vars(args), "buffer": stats})
    dist.barrier()
    dist.destroy_process_group()


def save(policy, src_dir, out_dir, rank, tied, info):
    from torch.distributed.checkpoint.state_dict import StateDictOptions, get_model_state_dict
    t0 = time.time()
    sd = get_model_state_dict(policy, options=StateDictOptions(full_state_dict=True, cpu_offload=True))
    if rank == 0:
        trained = {checkpoint_name(name): t for name, t in sd.items()}
        if tied:   # lm_head shares embed_tokens; the original checkpoint stores only embed_tokens
            emb = "model.language_model.embed_tokens.weight"
            trained.setdefault(emb, trained.get("lm_head.weight"))
            trained.pop("lm_head.weight", None)
        replaced, unknown = write_hf_checkpoint(trained, src_dir, out_dir)
        info.update({"replaced_tensors": replaced, "trained_keys_not_in_checkpoint": unknown[:10]})
        with open(os.path.join(out_dir, "TRAIN_INFO.json"), "w") as f:
            json.dump(info, f, indent=1)
        log(rank, f"saved {out_dir} ({replaced} tensors replaced) in {time.time() - t0:.0f}s")
    del sd
    dist.barrier()


if __name__ == "__main__":
    main()
