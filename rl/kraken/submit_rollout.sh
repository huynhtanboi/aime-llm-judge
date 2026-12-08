#!/usr/bin/env bash
# Submit RL phase 1 (rollouts) as one whole-node Kraken job. Run on devdsk in your own shell (source ~/.lf_env first).
#   rl/kraken/submit_rollout.sh NAME MODEL "TASKS" [N] [MAXTOK] [LIMIT]
#   e.g. rl/kraken/submit_rollout.sh louislzh-aime-ro-smoke Qwen3.5-4B "train=rl/data/train_pool.jsonl" 4 8192 16
# MODEL: a dir under s3://agi-dataprep-us-east-1/louislzh/lbr/models, or an s3:// checkpoint dir of a training job.
# env: SEED, SAMPLE_OFFSET (extend an earlier buffer: offset = its G), QUEUE (default obsidian-2-p4d.24xlarge-us-east-1-tas = 8 x A100 40GB),
#      PRIORITY (default LOW, user 12/8), NGPU (8), SEED (0), IMAGE
# Output: s3://obsidian-egress-prod-us-east-1/dataprep-output/louislzh/aime/rollouts/NAME/<task>/shard_*.jsonl.gz
set -euo pipefail
cd "$(dirname "$0")/../.."
export NAME=$1 MODEL=$2 TASKS=$3 N=${4:-16} MAXTOK=${5:-8192} LIMIT=${6:-}
export QUEUE=${QUEUE:-obsidian-2-p4d.24xlarge-us-east-1-tas} PRIORITY=${PRIORITY:-LOW} NGPU=${NGPU:-8} SEED=${SEED:-0} SAMPLE_OFFSET=${SAMPLE_OFFSET:-0}
export IMAGE=${IMAGE:-390403869367.dkr.ecr.us-east-1.amazonaws.com/agi-dataprep-multi-image-prod:louislzh-lbr-v1}
[ "$PRIORITY" != HIGH ] || { echo "HIGH priority is not allowed" >&2; exit 1; }
for t in $TASKS; do [ -f "${t#*=}" ] || { echo "missing task file ${t#*=}" >&2; exit 1; }; done
CODE_ID=$(bash rl/kraken/sync_code.sh) || { echo "code sync failed" >&2; exit 1; }
[ -n "$CODE_ID" ] || { echo "empty CODE_ID" >&2; exit 1; }
export CODE_ID
envsubst '${NAME} ${CODE_ID} ${MODEL} ${TASKS} ${N} ${MAXTOK} ${LIMIT} ${SEED} ${SAMPLE_OFFSET} ${NGPU} ${QUEUE} ${PRIORITY} ${IMAGE}' \
  < rl/kraken/rollout_job.yaml.tmpl > "/tmp/$NAME.yaml"
case "$QUEUE" in *pulsar*) echo "pulsar queues are not allowed" >&2; exit 1;; esac
case "$QUEUE" in *-tas) ;; *) sed -i '/gpuPerReplica/d' "/tmp/$NAME.yaml" ;; esac   # non-TAS pools: whole node
echo "submitting $NAME to $QUEUE ($PRIORITY, code $CODE_ID, $MODEL, n=$N, max_tokens=$MAXTOK, limit=${LIMIT:-all}, tasks: $TASKS)"
kraken jobs create -p obsidian -i "/tmp/$NAME.yaml"
