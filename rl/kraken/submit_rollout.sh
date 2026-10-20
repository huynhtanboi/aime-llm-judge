#!/usr/bin/env bash
# Submit RL phase 1 (rollouts) as one whole-node Kraken job. Run on devdsk in your own shell (source ~/.lf_env first).
#   rl/kraken/submit_rollout.sh NAME MODEL "TASKS" [N] [MAXTOK] [LIMIT]
#   e.g. rl/kraken/submit_rollout.sh louislzh-aime-ro-smoke Qwen3.5-4B "train=rl/data/train_pool.jsonl" 4 8192 16
# env: QUEUE (default o2-speech-p4-iad-sonic-tas = 8 x A100 40GB; o2-sonic-p5en-iad210 had 0 quota on 10/20),
#      PRIORITY (default NORMAL: one node), NGPU (8), SEED (0), IMAGE
# Output: s3://obsidian-egress-prod-us-east-1/dataprep-output/louislzh/aime/rollouts/NAME/<task>/shard_*.jsonl.gz
set -euo pipefail
cd "$(dirname "$0")/../.."
export NAME=$1 MODEL=$2 TASKS=$3 N=${4:-16} MAXTOK=${5:-8192} LIMIT=${6:-}
export QUEUE=${QUEUE:-o2-speech-p4-iad-sonic-tas} PRIORITY=${PRIORITY:-NORMAL} NGPU=${NGPU:-8} SEED=${SEED:-0}
export IMAGE=${IMAGE:-390403869367.dkr.ecr.us-east-1.amazonaws.com/agi-dataprep-multi-image-prod:louislzh-lbr-v1}
[ "$PRIORITY" != HIGH ] || { echo "HIGH priority is not allowed" >&2; exit 1; }
for t in $TASKS; do [ -f "${t#*=}" ] || { echo "missing task file ${t#*=}" >&2; exit 1; }; done
CODE_ID=$(bash rl/kraken/sync_code.sh) || { echo "code sync failed" >&2; exit 1; }
[ -n "$CODE_ID" ] || { echo "empty CODE_ID" >&2; exit 1; }
export CODE_ID
envsubst '${NAME} ${CODE_ID} ${MODEL} ${TASKS} ${N} ${MAXTOK} ${LIMIT} ${SEED} ${NGPU} ${QUEUE} ${PRIORITY} ${IMAGE}' \
  < rl/kraken/rollout_job.yaml.tmpl > "/tmp/$NAME.yaml"
case "$QUEUE" in *-tas) ;; *) sed -i '/gpuPerReplica/d' "/tmp/$NAME.yaml" ;; esac   # non-TAS pools: whole node
echo "submitting $NAME to $QUEUE ($PRIORITY, code $CODE_ID, $MODEL, n=$N, max_tokens=$MAXTOK, limit=${LIMIT:-all}, tasks: $TASKS)"
kraken jobs create -p obsidian -i "/tmp/$NAME.yaml"
