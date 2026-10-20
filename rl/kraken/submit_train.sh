#!/usr/bin/env bash
# Submit RL phase 2 (GRPO on a rollout buffer + evaluation of the checkpoints) as one whole-node Kraken job (devdsk).
#   rl/kraken/submit_train.sh NAME MODEL ROLLOUT_RUN SETTING ["TRAIN_ARGS"]
#   e.g. rl/kraken/submit_train.sh louislzh-aime-tr-c-q9b-v1 Qwen3.5-9B louislzh-aime-ro-q9b-v1 C "--epochs 4"
# env: QUEUE (default o2-ermis-p5en-iad210-novatts: 8 x H200), PRIORITY (NORMAL), NGPU (8), EVAL_N (16), EVAL_LIMIT,
#      MAX_RESTARTS (3), IMAGE. Never use pulsar queues.
# Output: s3://obsidian-egress-prod-us-east-1/dataprep-output/louislzh/aime/train/NAME/
set -euo pipefail
cd "$(dirname "$0")/../.."
export NAME=$1 MODEL=$2 ROLLOUT_RUN=$3 SETTING=$4 TRAIN_ARGS=${5:-}
export QUEUE=${QUEUE:-o2-ermis-p5en-iad210-novatts} PRIORITY=${PRIORITY:-NORMAL} NGPU=${NGPU:-8}
export EVAL_N=${EVAL_N:-16} EVAL_LIMIT=${EVAL_LIMIT:-} MAX_RESTARTS=${MAX_RESTARTS:-3}
export IMAGE=${IMAGE:-390403869367.dkr.ecr.us-east-1.amazonaws.com/agi-dataprep-multi-image-prod:louislzh-lbr-v1}
[ "$PRIORITY" != HIGH ] || { echo "HIGH priority is not allowed" >&2; exit 1; }
case "$QUEUE" in *pulsar*) echo "pulsar queues are not allowed" >&2; exit 1;; esac
aws s3 ls "s3://obsidian-egress-prod-us-east-1/dataprep-output/louislzh/aime/rollouts/$ROLLOUT_RUN/DONE.json" >/dev/null ||
  { echo "rollout run $ROLLOUT_RUN has no DONE.json" >&2; exit 1; }
CODE_ID=$(bash rl/kraken/sync_code.sh) || { echo "code sync failed" >&2; exit 1; }
[ -n "$CODE_ID" ] || { echo "empty CODE_ID" >&2; exit 1; }
export CODE_ID
envsubst '${NAME} ${CODE_ID} ${MODEL} ${ROLLOUT_RUN} ${SETTING} ${TRAIN_ARGS} ${EVAL_N} ${EVAL_LIMIT} ${NGPU} ${QUEUE} ${PRIORITY} ${MAX_RESTARTS} ${IMAGE}' \
  < rl/kraken/train_job.yaml.tmpl > "/tmp/$NAME.yaml"
case "$QUEUE" in *-tas) ;; *) sed -i '/gpuPerReplica/d' "/tmp/$NAME.yaml" ;; esac   # non-TAS pools: whole node
echo "submitting $NAME to $QUEUE ($PRIORITY, code $CODE_ID, $MODEL, buffer $ROLLOUT_RUN, setting $SETTING, args: ${TRAIN_ARGS:-none})"
kraken jobs create -p obsidian -i "/tmp/$NAME.yaml"
