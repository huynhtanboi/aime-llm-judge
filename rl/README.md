# RL experiments (Exp4.1)

Question: outcome-reward RL (RLVR) rewards every rollout with a correct final answer, including correct answers
reached through flawed reasoning. What does the policy learn from those?

Algorithm (Yue): sample G rollouts per training problem from the initial policy once, label each rollout, then run
GRPO from the same initial model on that fixed buffer under several reward settings.

| label | meaning | needs |
|---|---|---|
| IC | final answer wrong (or generation truncated) | rule check |
| GC | answer right, judge finds no error (C0) | judge |
| SC | answer right, judge finds an error | judge |
| AC | answer right, not judged yet | rule check |

| setting | reward 1 | reward 0 | excluded |
|---|---|---|---|
| A | GC | IC | SC |
| B | SC | IC | GC |
| C (RLVR baseline) | GC + SC (= AC) | IC | none |

Setting C needs no judge, so it is run first; A and B reuse the same buffer once judge labels exist.
Rewards and labels: `rl/common.py` (`SETTINGS`, `outcome_label`, `answer_ok`).

## Status

- [x] Training pool: `rl/data/train_pool.jsonl`, 812 problems, AIME 1983-2017 and 2021-2023 (`rl/build_pool.py`).
- [x] Phase 1 rollout generation: `rl/rollout.py` + `rl/kraken/` (vLLM 0.30, one process per GPU).
  Smoke test `louislzh-aime-ro-smoke` (Qwen3.5-4B, 16 + 16 problems x 4) passed on 10/20.
- [x] Phase 2 GRPO trainer on the fixed buffer: `rl/train_grpo.py` (FSDP2, one node) + `rl/kraken/submit_train.sh`.
  Smoke test `louislzh-aime-tr-smoke2` (4B, 7 groups, 4 steps) passed on 10/20: first-step importance ratios exactly 1,
  saved checkpoints load in vLLM and were evaluated.
- [x] Evaluation of trained checkpoints on AIME 2024-2026 (same job, after training).
- [ ] Judge labels (GC/SC) for settings A and B.

## Results

Evaluation protocol v2 (`eval32`): AIME 2024-2026 (90 problems) + AIME 2018-2020 (90 problems), 32 rollouts each,
same prompt, sampling and seeds for every row. Protocol v1 (`eval`, used by the first run below): 2024-2026 only, 16
rollouts. Diff = accuracy minus base, 95% paired bootstrap CI over problems (`rl/compare_evals.py`).

Buffer `louislzh-aime-ro-q9b-v1`: 812 x 16 rollouts, accuracy 0.692, truncated 0.267; 502 groups mixed (8,032
rollouts used), 247 all correct, 63 all wrong.

### Setting C, seed 0, 4 epochs (protocol v1)

| model | accuracy | pass@16 | truncated | accuracy if finished | diff |
|---|---|---|---|---|---|
| base | 0.503 | 0.789 | 0.429 | 0.882 | |
| setting C, epoch 1 | 0.541 | 0.833 | 0.388 | 0.883 | +0.037 [+0.008, +0.068] |
| setting C, epoch 2 | 0.528 | 0.811 | 0.389 | 0.865 | +0.025 [-0.001, +0.051] |
| setting C, epoch 3 | 0.515 | 0.778 | 0.427 | 0.898 | +0.011 [-0.013, +0.035] |
| setting C, epoch 4 | 0.524 | 0.800 | 0.421 | 0.904 | +0.020 [-0.002, +0.043] |

Training `louislzh-aime-tr-c-q9b-v1` (128 steps, 40 s/step on 8 x H200): first-step ratios exactly 1; clip fraction
0.0015 / 0.0054 / 0.011 / 0.017 and k3 KL 0.0004 / 0.0027 / 0.0021 / 0.0036 in epochs 1-4; entropy flat (0.21).
The epoch-1 gain comes from fewer truncated rollouts (accuracy among finished rollouts is unchanged) and fades over
the later, more off-policy epochs. One seed only.

### Setting C, 1 epoch, 3 seeds (protocol v2: 180 problems x 32)

Jobs `louislzh-aime-tr-c-q9b-s1`, `-s2` (seeds 1, 2; 1 epoch), `louislzh-aime-ev-c-q9b-s0` (seed-0 checkpoints
re-evaluated), `louislzh-aime-ro-q9b-ev32` (base). Combined 2024-2026 + 2018-2020:

| model | accuracy | pass@32 | truncated | accuracy if finished | diff |
|---|---|---|---|---|---|
| base | 0.513 | 0.844 | 0.419 | 0.883 | |
| C, epoch 1, seed 0 | 0.545 | 0.872 | 0.381 | 0.882 | +0.032 [+0.019, +0.045] |
| C, epoch 1, seed 1 | 0.540 | 0.861 | 0.388 | 0.882 | +0.027 [+0.014, +0.040] |
| C, epoch 1, seed 2 | 0.545 | 0.850 | 0.386 | 0.887 | +0.032 [+0.018, +0.045] |
| C, epoch 2, seed 0 | 0.543 | 0.894 | 0.385 | 0.883 | +0.030 [+0.018, +0.043] |
| C, epoch 3, seed 0 | 0.530 | 0.850 | 0.405 | 0.890 | +0.016 [+0.003, +0.030] |
| C, epoch 4, seed 0 | 0.517 | 0.861 | 0.427 | 0.901 | +0.003 [-0.008, +0.015] |

Per set, epoch 1: 2024-2026 base 0.496 -> 0.532 / 0.527 / 0.528; 2018-2020 base 0.531 -> 0.559 / 0.553 / 0.561.

- Seed-to-seed spread of the C arm is 0.005 (training noise); the measurement CI half-width on 180 x 32 is 0.013.
  An A/B difference below about 0.015 in accuracy will not be resolvable with 3 seeds; process-quality metrics
  (judge) are the primary comparison.
- The whole gain is fewer truncations (0.419 -> 0.38); accuracy among finished rollouts is unchanged (0.883 -> 0.882-0.887).
  Epochs 3-4 over the fixed buffer undo the gain. Protocol for A/B: 1 epoch per arm, 3 seeds.

## Trainer

- Old log-probs are recomputed with the initial model before the first update (not taken from vLLM), so the first
  step's ratios are 1; the buffer is never refreshed, so later steps are off-policy, bounded by the PPO clip (0.2).
- Loss: PPO-clip surrogate, token-mean over the global batch, no KL term (k3 KL to the initial policy is logged);
  AdamW lr 1e-6, grad clip 1.0, 16 groups per step, 4 epochs over the buffer, checkpoint after each epoch.
- Environment: the vLLM 0.30.0 wheelhouse (torch 2.13, transformers 5.18, Triton 3.7.1) plus fla 0.5.2
  (`s3://agi-dataprep-us-east-1/louislzh/aime/env/wheels/`). The image's own env has Triton 3.5.1, under which fla
  refuses the Qwen3.5 gated delta-rule backward on Hopper GPUs (wrong gradients, fla #640).
- Checkpoints keep the original HF layout (original shards with the language-model tensors replaced; vision and MTP
  tensors stay original), so vLLM loads them like the base model.
- Metrics per step in `train/<job>/metrics.jsonl`: loss, clip_frac, ratio_mean, ratio_max_dev, kl_k3, entropy,
  grad_norm.

## Fixed choices

- Policy: Qwen3.5-9B (main), Qwen3.5-4B (pipeline tests); non-thinking mode, as in `data/solutions/`.
- Prompt `v1` in `rl/common.py`. The prompt behind `data/solutions/` is not in the repo; v1 reproduces its visible
  format ("Step k:" blocks, final line `ANSWER: N`).
- Sampling: temperature 1, top_p 1, no top_k, G = 16, max 8192 new tokens (the cap of the existing samples: every
  existing sample without an `ANSWER:` line stops at 8192 tokens).
- Reward check is strict: the last non-empty line must be `ANSWER: <int>` and the generation must have stopped on
  its own. `judge.py`'s rule (last `\boxed{}`, else last integer) also credits truncated text that happens to end in
  the right number (3 of 2,880 existing samples).
- Held out from training: 2024-2026 (main evaluation, `data/problems/aime_2024_2026.jsonl`) and 2018-2020
  (`data/problems/aime_2018_2020.jsonl`). Dropped: 16 problems whose picture is missing and 2022-II-8 (two accepted
  answers).

## Where things live

| what | where |
|---|---|
| code | this repo; pods get an immutable package `s3://agi-dataprep-us-east-1/louislzh/code/aime-<id>.tar.gz` |
| model weights | `s3://agi-dataprep-us-east-1/louislzh/lbr/models/<model>` (shared with LBR, read-only) |
| rollouts, checkpoints, eval outputs | `s3://obsidian-egress-prod-us-east-1/dataprep-output/louislzh/aime/` (pods can write only here) |
| devdsk | code and small summary tables (`rl/results/`) only |

## Run (devdsk)

Queues (10/27): Sonic's P5e nodes were moved to Project Thor, so `o2-ermis-p5e-sonic-tas` has quota 0; Sonic's
capacity is now `o2-sonic-p5en-iad210` (32 x p5en, 8 x H200 each), which is the default for judge and training jobs;
`o2-ermis-p5en-iad210-novatts` (16 x p5en) is the alternative. The platform's `idle_workload_termination` policy stops
jobs whose GPUs idle for hours, so judge workers exit after 20 idle minutes (IDLE_MIN) and are re-launched when work exists.
Rollouts default to `o2-speech-p4-iad-sonic-tas` (one p4d node, 8 x A100 40GB, NORMAL); training defaults to
`o2-ermis-p5en-iad210-novatts` (one p5en node, 8 x H200). Only sonic and ermis queues, never pulsar. In a sandboxed
agent session (`AWS_CONFIG_FILE` under `~/.sbox-session/`), first vend credentials for the profiles
`kraken-537124963878-ScientistRole-Obsidian-Leviathan-prod-11-us-east-1` (Kraken) and `dataprep` (S3), then run with
`AWS_PROFILE=dataprep`.

```bash
source ~/.lf_env
cd ~/projects/aime-llm-judge
# 1. smoke test: Qwen3.5-4B, first 16 problems of each task, 4 rollouts each (12 min on 10/20, mostly setup)
rl/kraken/submit_rollout.sh louislzh-aime-ro-smoke Qwen3.5-4B \
  "train=rl/data/train_pool.jsonl eval=data/problems/aime_2024_2026.jsonl" 4 8192 16
# 2. full buffer: Qwen3.5-9B, 812 training problems + the 90 evaluation problems, 16 rollouts each
rl/kraken/submit_rollout.sh louislzh-aime-ro-q9b-v1 Qwen3.5-9B \
  "train=rl/data/train_pool.jsonl eval=data/problems/aime_2024_2026.jsonl" 16 8192
# watch / summarize
kraken -p obsidian jobs describe -j louislzh-aime-ro-smoke
python3 rl/summarize_rollouts.py louislzh-aime-ro-smoke
# 3. GRPO, setting C, on that buffer (+ evaluation of each epoch's checkpoint, 16 rollouts per eval problem)
rl/kraken/submit_train.sh louislzh-aime-tr-c-q9b-v1 Qwen3.5-9B louislzh-aime-ro-q9b-v1 C "--epochs 4"
python3 rl/summarize_rollouts.py \
  s3://obsidian-egress-prod-us-east-1/dataprep-output/louislzh/aime/train/louislzh-aime-tr-c-q9b-v1/eval/ckpt_epoch4
```

Output format (one line per problem, gzip jsonl): `{id, gt, prompt_ids, samples: [{sample_idx, text, response_ids,
finish_reason, n_tokens, pred, answer_ok}]}`. The `eval` task gives the base model's accuracy on the evaluation set
under exactly the RL prompt and sampling settings.


## Judge labels (GC / SC)

Round 1 and the first follow-ups (10/21-24) were labelled by GPT-5.6-luna through the aixor.cc gateway
(`rl/judge_buffer.py`, `rl/judge_eval.py`; files `rl/data/labels/**/*__gpt-5.6-luna.jsonl`). The gateway ran out of
balance twice, so from 10/25 the judge is **Kimi-K2.6 served by vLLM on Kraken** (thinking on, temperature 1,
32,768 output tokens, two re-samples when the output hits the cap; same system prompt and user format as `judge.py`).
Validation on 1,000 Luna-labelled rollouts (500 GC + 500 SC): agreement 0.68, kappa 0.35; Kimi flags 40% of Luna's SC
and clears 94% of Luna's GC, so it is the more lenient judge (SC share of the round-1 buffer: Luna 0.56, Kimi 0.21).
All experiments below are being redone with Kimi labels (`*__kimi-k2.6.jsonl`); the Luna results stay in
`rl/EXPERIMENT.md` for comparison.

```bash
# 1. task files (one line per rollout to judge) -> s3://agi-dataprep-us-east-1/louislzh/aime/judge_in/<name>.jsonl.gz
.venv/bin/python rl/make_judge_tasks.py buffer /tmp/aime_buf/<run> [--with <other runs>] --out judge_<name>
.venv/bin/python rl/make_judge_tasks.py eval /tmp/aime_eval/<train job> --name <model> --per-problem 8 --out judge_eval_<model>
# 2. one whole node per shard (Kimi-K2.6 TP=8 on 8 x H200; ~250 judgements/h per node incl. thinking)
for i in $(seq 0 11); do SHARD=$i NSHARDS=12 QUEUE=o2-sonic-p5en-iad210 \
  rl/kraken/submit_judge.sh louislzh-aime-jk-<set>-$i kimi26 "judge_<name1> judge_<name2>"; done
# 3. progress, then merge the shards into label files
.venv/bin/python rl/collect_judge.py status "louislzh-aime-jk-<set>-*"
.venv/bin/python rl/collect_judge.py buffer judge_<name> <run> --jobs "louislzh-aime-jk-<set>-*"   # -> rl/data/labels/<run>__kimi-k2.6.jsonl
.venv/bin/python rl/collect_judge.py eval judge_eval_<model> --jobs "louislzh-aime-jk-<set>-*"      # -> rl/data/labels/eval/<model>__kimi-k2.6.jsonl
```

Label files travel to the training pods inside the code package, so `train_grpo.py --labels rl/data/labels/...` works
unchanged. Job-name tag for the Kimi re-run: `-k-` (`louislzh-aime-tr-pa-k-s0`, `louislzh-aime-ro-pa-k-r2`, ...).

## Follow-up experiments (started 10/23)

### Exp 1: remove the "finish your answer" signal

Hypothesis: round-1 arms were indistinguishable because the dominant training signal was finished-vs-truncated
(42% of base rollouts hit the 8192-token cap), which drowns the process signal. Design: `--exclude-truncated`
(truncated rollouts take no part; negatives are finished-but-wrong only). The round-1 buffer has only 525 finished-wrong
rollouts, so the buffer is extended with 32 more base rollouts per problem (`louislzh-aime-ro-q9b-v1x`, seed 1,
`--sample-offset 16`, sample_idx 16..47). Judge labels: all correct rollouts of groups that contain a finished-wrong
rollout (`judge_buffer.py <run> --with <run0> --need-finished-wrong`). Then paired A/B/C x 3 seeds with
`--exclude-truncated --paired`, buffer = both runs.

### Exp 2: multi-round RL

Rounds 2..5 per arm from its own round-1 checkpoint (`louislzh-aime-tr-p{a,b,c}-q9b-s0/ckpt_epoch1`), 1 seed:
rollout 16 x 812 from the current checkpoint (`louislzh-aime-ro-p<a>-r<k>`, seed k) -> judge correct rollouts of mixed
groups -> paired training within the arm's own buffer (k = min(#GC, #SC), IC negatives; truncated = wrong, as in RLVR)
-> training job also evaluates the checkpoint and generates the next round's buffer (`NEXT_ROLLOUT=...`).
Fresh AdamW state each round. About 5,000 labels per arm-round.

```bash
# round k (k>=2), arm a in {pa,pb,pc}; prev = louislzh-aime-tr-<a>-k-r<k-1> (round 1: louislzh-aime-tr-<a>-k-s0)
aws s3 sync s3://obsidian-egress-prod-us-east-1/dataprep-output/louislzh/aime/rollouts/louislzh-aime-ro-<a>-k-r<k>/ /tmp/aime_mr/louislzh-aime-ro-<a>-k-r<k>/
.venv/bin/python rl/make_judge_tasks.py buffer /tmp/aime_mr/louislzh-aime-ro-<a>-k-r<k> --out judge_<a>_k_r<k>
# ... judge (submit_judge.sh, sharded), then collect_judge.py buffer judge_<a>_k_r<k> louislzh-aime-ro-<a>-k-r<k> --jobs ...
rl/kraken/submit_round.sh <a> <k>        # TAG=k JUDGE=kimi-k2.6 by default
```


## On-policy GRPO (started 11/6)

The two-phase runs above are off-policy and tiny (25 steps per round, lr 1e-6, KL < 0.004): the five reward rules did not
separate, and we cannot tell "insensitive" from "did not move". `rl/train_onpolicy.py` is standard on-policy GRPO on one
node: each rank holds an FSDP shard of the policy and its own in-process vLLM engine (TP=1, 45% of the GPU); every step
the current weights are exported (per-parameter all-gather, bf16 safetensors in /tmp) and reloaded into vLLM in place
(`collective_rpc("reload_weights")`, ~6 s), 12 problems x 32 rollouts are sampled (4 per rank, 16,384-token cap), the
first 8 groups with mixed outcomes are kept, advantages are group-normalised, and ONE gradient step is taken (ratio = 1,
no clipping needed). lr 2e-6, 400 steps (~5 passes over the 812 problems). Evaluation (180 problems x 32, 16k) and a
checkpoint every 100 steps; resume from the latest checkpoint on S3.

Reward rules without a judge: `answer` (standard RLVR), `random` (per group r ~ Bernoulli(group accuracy): same
advantage scale, zero information; the spurious-reward control), `finish` (1 iff the rollout finished).

```bash
rl/kraken/submit_onpolicy.sh louislzh-aime-op-answer-s0 Qwen3.5-9B answer 0          # one node, ~30-35 h
# base model at the 16k cap (the old 8k baseline is not comparable)
rl/kraken/submit_rollout.sh louislzh-aime-ro-q9b-ev32-16k Qwen3.5-9B "eval=... eval18=..." 32 16384
python rl/summarize_rollouts.py s3://.../train/louislzh-aime-op-answer-s0/eval32/step400
```
Launched 11/6: answer / random / finish x seeds 0-2. Judged rules (reward clean / flawed) on-policy would need the
judge inside the loop (chunked: sample 64 problems, judge on a pool of nodes, train 4 steps); not implemented yet.
