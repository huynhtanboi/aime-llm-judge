#!/usr/bin/env bash
# PLAN_N protocol runs (process_feedback_v1).   rl/kraken/submit_n.sh NAME COND SEED [EXTRA_TRAIN_ARGS]
#   COND:  O       Outcome-only (answer rule; no training-time judge)
#          H       Hard gate   (gate, SC reward 0, every correct rollout judged)
#          Hpi     Group-shuffled gate (H + --shuffle-gate)
#          c<x>    gate with SC reward x, e.g. c0.5 (FAPO-style), c0.25, c0.75
#   env:   SCHED=fresh (default: 8 problems x 16, one update per round, 144 rounds) | block (96 x 16 per chunk, 12 fixed
#          8-problem minibatches, PLAN_N 10.1); LR (2e-6), KL (0), STEPS (144), JUDGE_PREFIX (qn), JUDGE_SHARDS (8),
#          QUEUE (obsidian-2-p4d.24xlarge-us-east-1-tas: 8 x A100 40 GB), plus everything submit_onpolicy.sh takes (RESUME_JOB, RUN_TAG, ...).
# Everything that defines the protocol is fixed HERE so that runs differ only in COND / SEED / the pilot's LR, KL and SCHED.
# Hardware arguments (--cpu-offload --vllm-sleep --gpu-mem --max-num-seqs) do not change the computation.
set -euo pipefail
cd "$(dirname "$0")/../.."
NAME=$1 COND=$2 SEED=${3:-0} EXTRA=${4:-}
SCHED=${SCHED:-fresh} LR=${LR:-2e-6} KL=${KL:-0} STEPS=${STEPS:-144} JUDGE_PREFIX=${JUDGE_PREFIX:-qn} JUDGE_SHARDS=${JUDGE_SHARDS:-8}
export QUEUE=${QUEUE:-obsidian-2-p4d.24xlarge-us-east-1-tas}

PROTO="--problems rl/data/splits/train_v1.jsonl --eval-task dev=rl/data/splits/dev_v1.jsonl:8 --eval-n 8
  --problems-per-step 8 --group-size 16 --max-tokens 16384 --adv-norm none --loss-denom fixed --minibatch fixed
  --clip 0.2 --max-grad-norm 1.0 --warmup-steps 10 --weight-decay 0 --lr $LR --kl $KL --steps $STEPS --ckpt-every 24 --eval-every 24
  --snapshot-every 1 --stop-after-idle 0"
case "$SCHED" in
  fresh) PROTO="$PROTO --chunk-problems 8 --steps-per-chunk 1";;
  block) PROTO="$PROTO --chunk-problems 96 --steps-per-chunk 12";;
  *) echo "SCHED must be fresh or block" >&2; exit 1;;
esac
HW="--cpu-offload --vllm-sleep --gpu-mem 0.85 --max-num-seqs 64"
case "$QUEUE" in *p4*) ;; *) HW="--gpu-mem 0.45";; esac      # H200 / B200: the old side-by-side layout
JUDGE="--judge-all --judge-prefix $JUDGE_PREFIX --judge-shards $JUDGE_SHARDS --judge-timeout 14400"
case "$COND" in
  O)    RULE=answer; ARGS="$PROTO";;
  H)    RULE=gate;   ARGS="$PROTO $JUDGE --sc-reward 0";;
  Hpi)  RULE=gate;   ARGS="$PROTO $JUDGE --sc-reward 0 --shuffle-gate";;
  c*)   RULE=gate;   ARGS="$PROTO $JUDGE --sc-reward ${COND#c}";;
  *) echo "unknown COND $COND" >&2; exit 1;;
esac
ARGS="$(echo $ARGS $HW $EXTRA | tr -s ' ')"
echo "protocol_version process_feedback_v1 | cond $COND | sched $SCHED | lr $LR | kl $KL | seed $SEED"
exec rl/kraken/submit_onpolicy.sh "$NAME" Qwen3.5-9B "$RULE" "$SEED" "$ARGS"
