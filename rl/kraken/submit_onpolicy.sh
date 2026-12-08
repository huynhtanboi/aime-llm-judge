#!/usr/bin/env bash
# Submit an on-policy GRPO run (one node).   rl/kraken/submit_onpolicy.sh NAME MODEL RULE [SEED] ["TRAIN_ARGS"]
#   RULE: answer | random | finish | clean | flawed | clean_pen (rl/train_onpolicy.py). Judged rules need judge workers on
#   the same prefix, e.g. SHARD=i NSHARDS=4 QUEUE_PREFIX=q4 MAXLEN=65536 rl/kraken/submit_judge.sh <job> kimi26dp "", and
#   TRAIN_ARGS like "--judge-prefix q4 --judge-shards 4 --chunk-problems 48 --steps-per-chunk 6 --group-size 16 --steps 200"
#   e.g. rl/kraken/submit_onpolicy.sh louislzh-aime-op-answer-s0 Qwen3.5-9B answer 0
#        rl/kraken/submit_onpolicy.sh louislzh-aime-op-smoke Qwen3.5-9B answer 0 "--steps 2 --group-size 8 --sample-problems 4 --problems-per-step 2 --max-tokens 2048 --eval-every 2 --eval-n 8 --eval-limit 4 --ckpt-every 2"
# env: QUEUE (o2-ermis-p5e-sonic-int-tas -- user 12/8 PST: all experiments go to o2-ermis-p5e-sonic-int-tas (8 x H200); on A100 pass the --cpu-offload/--vllm-sleep flags, submit_n.sh does), PRIORITY (LOW: user 12/8 "以后都提交 low priority"; HIGH is refused), NGPU (8), MAX_RESTARTS (40, the platform maximum: preemptions resume from the last
#      checkpoint), RESUME_JOB (continue from an earlier job's latest checkpoint), RUN_TAG (judge task prefix to inherit; default:
#      the predecessor's), BRANCH_FROM=<job>:<step> (start a NEW run from that job's checkpoint: own run tag, fresh chunks;
#      e.g. partial credit for 48 steps then clean_pen), ALLOW_FRESH=1 (with RESUME_JOB: the predecessor was stopped before
#      its first checkpoint -- restart at step 0 under the SAME run tag, replaying its saved chunks and verdicts), IMAGE.
#      Only sonic/ermis queues.
set -euo pipefail
cd "$(dirname "$0")/../.."
export NAME=$1 MODEL=$2 RULE=$3 SEED=${4:-0} TRAIN_ARGS=${5:-}
export QUEUE=${QUEUE:-o2-ermis-p5e-sonic-int-tas} PRIORITY=${PRIORITY:-LOW} NGPU=${NGPU:-8} MAX_RESTARTS=${MAX_RESTARTS:-40} RESUME_JOB=${RESUME_JOB:-} RUN_TAG=${RUN_TAG:-} BRANCH_FROM=${BRANCH_FROM:-} ALLOW_FRESH=${ALLOW_FRESH:-0}
case "$QUEUE" in *ap-south-1*) REG=ap-south-1;; *) REG=us-east-1;; esac   # the image must live in the node pool's region (same tag in both)
export IMAGE=${IMAGE:-390403869367.dkr.ecr.$REG.amazonaws.com/agi-dataprep-multi-image-prod:louislzh-lbr-v1}
[ "$PRIORITY" != HIGH ] || { echo "HIGH priority is not allowed" >&2; exit 1; }
case "$QUEUE" in *pulsar*) echo "pulsar queues are not allowed" >&2; exit 1;; esac
case "$QUEUE" in obsidian-2-p4d.*|obsidian-2-p5e.*|obsidian-2-p6-b200.*|*sonic*|o2-ermis-p6-b200.48xlarge-ap-south-1-nt-tas) ;; *) echo "only the nodepool queues (obsidian-2-<nodepool>) or Sonic's own queues are allowed" >&2; exit 1;; esac
case "$RULE" in answer|random|finish|clean|flawed|clean_pen|partial|gate) ;; *) echo "unknown rule $RULE" >&2; exit 1;; esac
case "$QUEUE" in *ap-south-1*) export S3_MODELS=${S3_MODELS:-s3://agi-dataprep-ap-south-1/louislzh};; *) export S3_MODELS=${S3_MODELS:-s3://agi-dataprep-us-east-1/louislzh};; esac
CODE_ID=$(bash rl/kraken/sync_code.sh) || { echo "code sync failed" >&2; exit 1; }
export CODE_ID
envsubst '${NAME} ${CODE_ID} ${MODEL} ${RULE} ${SEED} ${TRAIN_ARGS} ${NGPU} ${QUEUE} ${PRIORITY} ${MAX_RESTARTS} ${IMAGE} ${RESUME_JOB} ${RUN_TAG} ${BRANCH_FROM} ${ALLOW_FRESH} ${S3_MODELS}' \
  < rl/kraken/onpolicy_job.yaml.tmpl > "/tmp/$NAME.yaml"
case "$QUEUE" in *-tas) ;; *) sed -i '/gpuPerReplica/d' "/tmp/$NAME.yaml" ;; esac
echo "submitting $NAME to $QUEUE ($PRIORITY, code $CODE_ID, $MODEL, rule $RULE, seed $SEED${RESUME_JOB:+, resume from $RESUME_JOB}${BRANCH_FROM:+, branch from $BRANCH_FROM}, args: ${TRAIN_ARGS:-defaults})"
kraken jobs create -p obsidian -i "/tmp/$NAME.yaml"
