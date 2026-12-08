#!/usr/bin/env bash
# Submit RL phase 2 (GRPO on a rollout buffer + evaluation of the checkpoints) as one whole-node Kraken job (devdsk).
#   rl/kraken/submit_train.sh NAME MODEL ROLLOUT_RUN SETTING ["TRAIN_ARGS"]
#   e.g. rl/kraken/submit_train.sh louislzh-aime-tr-c-q9b-s1 Qwen3.5-9B louislzh-aime-ro-q9b-v1 C "--epochs 1 --seed 1"
#   Evaluation-only (checkpoints of an earlier training job, under the current evaluation protocol):
#   TRAIN_JOB=louislzh-aime-tr-c-q9b-v1 rl/kraken/submit_train.sh louislzh-aime-ev-c-q9b-s0 Qwen3.5-9B louislzh-aime-ro-q9b-v1 C
# MODEL: dir under .../lbr/models or an s3:// checkpoint dir; ROLLOUT_RUN: one or several run names (quoted, space-separated).
# env: NEXT_ROLLOUT / NEXT_N / NEXT_SEED (generate the next round's buffer after evaluation);
#      QUEUE (default o2-ermis-p5en-iad210-novatts: 8 x H200), PRIORITY (LOW: user 12/8 "以后都提交 low priority"; HIGH is refused), NGPU (8), MAX_RESTARTS (3), IMAGE;
#      evaluation protocol: EVAL_N (32), EVAL_TASKS (AIME 2024-2026 + 2018-2020), EVAL_TAG (eval32), EVAL_CKPTS, EVAL_LIMIT.
#      Only sonic and ermis queues; never pulsar.
# Output: s3://obsidian-egress-prod-us-east-1/dataprep-output/louislzh/aime/train/${TRAIN_JOB:-NAME}/
set -euo pipefail
cd "$(dirname "$0")/../.."
export NAME=$1 MODEL=$2 ROLLOUT_RUN=$3 SETTING=$4 TRAIN_ARGS=${5:-} TRAIN_JOB=${TRAIN_JOB:-}
export NEXT_ROLLOUT=${NEXT_ROLLOUT:-} NEXT_N=${NEXT_N:-16} NEXT_SEED=${NEXT_SEED:-0}
export QUEUE=${QUEUE:-obsidian-2-p5e.48xlarge-us-east-1-tas} PRIORITY=${PRIORITY:-LOW} NGPU=${NGPU:-8} MAX_RESTARTS=${MAX_RESTARTS:-3}
export EVAL_N=${EVAL_N:-32} EVAL_TAG=${EVAL_TAG:-eval32} EVAL_CKPTS=${EVAL_CKPTS:-} EVAL_LIMIT=${EVAL_LIMIT:-}
export EVAL_TASKS=${EVAL_TASKS:-"eval=data/problems/aime_2024_2026.jsonl eval18=data/problems/aime_2018_2020.jsonl"}
export IMAGE=${IMAGE:-390403869367.dkr.ecr.us-east-1.amazonaws.com/agi-dataprep-multi-image-prod:louislzh-lbr-v1}
[ "$PRIORITY" != HIGH ] || { echo "HIGH priority is not allowed" >&2; exit 1; }
case "$QUEUE" in *pulsar*) echo "pulsar queues are not allowed" >&2; exit 1;; esac
case "$QUEUE" in obsidian-2-p4d.*|obsidian-2-p5e.*|obsidian-2-p6-b200.*|*sonic*|o2-ermis-p6-b200.48xlarge-ap-south-1-nt-tas) ;; *) echo "only the nodepool queues (obsidian-2-<nodepool>) or Sonic's own queues are allowed" >&2; exit 1;; esac
for t in $EVAL_TASKS; do [ -f "${t#*=}" ] || { echo "missing eval file ${t#*=}" >&2; exit 1; }; done
for r in $ROLLOUT_RUN; do
  aws s3 ls "s3://obsidian-egress-prod-us-east-1/dataprep-output/louislzh/aime/rollouts/$r/DONE.json" >/dev/null ||
    { echo "rollout run $r has no DONE.json" >&2; exit 1; }
done
case "$MODEL" in s3://*) aws s3 ls "$MODEL/config.json" >/dev/null || { echo "no config.json under $MODEL" >&2; exit 1; };; esac
[ -z "$TRAIN_JOB" ] || aws s3 ls "s3://obsidian-egress-prod-us-east-1/dataprep-output/louislzh/aime/train/$TRAIN_JOB/TRAIN_DONE" >/dev/null ||
  { echo "training job $TRAIN_JOB has no TRAIN_DONE" >&2; exit 1; }
CODE_ID=$(bash rl/kraken/sync_code.sh) || { echo "code sync failed" >&2; exit 1; }
[ -n "$CODE_ID" ] || { echo "empty CODE_ID" >&2; exit 1; }
export CODE_ID
envsubst '${NAME} ${CODE_ID} ${MODEL} ${ROLLOUT_RUN} ${SETTING} ${TRAIN_ARGS} ${TRAIN_JOB} ${EVAL_N} ${EVAL_TAG} ${EVAL_TASKS} ${EVAL_CKPTS} ${EVAL_LIMIT} ${NEXT_ROLLOUT} ${NEXT_N} ${NEXT_SEED} ${NGPU} ${QUEUE} ${PRIORITY} ${MAX_RESTARTS} ${IMAGE}' \
  < rl/kraken/train_job.yaml.tmpl > "/tmp/$NAME.yaml"
case "$QUEUE" in *-tas) ;; *) sed -i '/gpuPerReplica/d' "/tmp/$NAME.yaml" ;; esac   # non-TAS pools: whole node
echo "submitting $NAME to $QUEUE ($PRIORITY, code $CODE_ID, $MODEL, buffer $ROLLOUT_RUN, setting $SETTING, args: ${TRAIN_ARGS:-none}, eval $EVAL_TAG n=$EVAL_N${TRAIN_JOB:+, eval-only of $TRAIN_JOB})"
kraken jobs create -p obsidian -i "/tmp/$NAME.yaml"
