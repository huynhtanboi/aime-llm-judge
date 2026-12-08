#!/usr/bin/env bash
# Submit an on-cluster judge job (one whole node).   rl/kraken/submit_judge.sh NAME MODELSHORT "TASKS" [LIMIT]
#   TASKS may list several task files (space-separated); the job judges shard SHARD of NSHARDS of all of them in one pool.
#   Persistent worker instead: QUEUE_PREFIX=q1 rl/kraken/submit_judge.sh NAME MODELSHORT "" -> judges every file under
#   s3://.../aime/judge_in/q1/ as it appears, exits after IDLE_MIN (20, max 60) minutes without new files. The platform's
#   idle_workload_termination stops GPU jobs idle for ~2 h (11/16: 16 workers with IDLE_MIN=240 were stopped), so IDLE_MIN is capped at 60.
#   MODELSHORT: kimi26 | dsv4 | dsv41 | glm53 | minimax27 | minimax3 | qwen35a3   (model dir, TP and vLLM flags below,
#               as used by the LBR multi-model runs); TASKS = file name under s3://.../louislzh/aime/judge_in/ (no suffix)
# env: SHARD (0), NSHARDS (1), TAKE (2: work units a queue worker judges per round), JUDGE_IN (task root; training pods write
#      to s3://obsidian-egress-prod-us-east-1/dataprep-output/louislzh/aime/judge_in), THINK (1 = reasoning on [default], 0 = off), TEMP (1.0), MAXTOK (32768), MAXLEN (49152),
#      CONC (64), QUEUE, PRIORITY (LOW: user 12/8 "以后都提交 low priority"; HIGH is refused), IMAGE, MAX_RESTARTS (40: preempted workers resume their uploaded verdicts)
set -euo pipefail
cd "$(dirname "$0")/../.."
export NAME=$1 SHORT=$2 TASKS=$3 LIMIT=${4:-}
case "${QUEUE:-}" in *ap-south-1*) REG=ap-south-1;; *) REG=us-east-1;; esac   # the image must live in the node pool's region (same tag in both)
R=390403869367.dkr.ecr.$REG.amazonaws.com/agi-dataprep-multi-image-prod
THINK=${THINK:-1}
case $SHORT in
  kimi26)    MODEL=Kimi-K2.6;           TP=8; X="--trust-remote-code --language-model-only"; ON='{"thinking": true}'; OFF='{"thinking": false}';;
  kimi26dp)  MODEL=Kimi-K2.6;           TP=1; DP=8; X="--trust-remote-code --language-model-only --max-num-batched-tokens 4096 --max-num-seqs 20"; ON='{"thinking": true}'; OFF='{"thinking": false}'
             GPU_UTIL=${GPU_UTIL:-0.95}; CONC=${CONC:-160}   # DP attention + EP: 4-5x the KV cache of TP=8 (MLA cache is replicated under TP); 20 seqs/rank avoids KV thrash
             # B200 (sm100): vLLM's default FLASHINFER_MLA downloads trtllm-gen cubins from nvidia.com at start-up, which pods cannot
             # reach (11/10: "Failed to get checksums.txt"); CUTLASS_MLA is compiled into the wheel
             [ "$REG" = ap-south-1 ] && X="$X --attention-backend ${MLA_BACKEND:-CUTLASS_MLA}";;
  dsv4)      MODEL=DeepSeek-V4-Flash;   TP=4; X="--trust-remote-code --tokenizer-mode deepseek_v4"; ON='{"enable_thinking": true}'; OFF='{"enable_thinking": false}';;
  dsv41)     MODEL=DeepSeek-V4.1-Flash; TP=8; X="--trust-remote-code --tokenizer-mode deepseek_v4"; ON='{"enable_thinking": true}'; OFF='{"enable_thinking": false}';;
  glm53)     MODEL=GLM-5.3-Flash;       TP=4; X="--trust-remote-code --language-model-only"; ON='{}'; OFF='{"reasoning_effort": "low"}';;
  minimax27) MODEL=MiniMax-M2.7;        TP=4; X="--trust-remote-code"; ON='{}'; OFF='{}';;
  minimax3)  MODEL=MiniMax-M3-MXFP8;    TP=8; X="--trust-remote-code --language-model-only"; ON='{"thinking_mode": "enabled"}'; OFF='{"thinking_mode": "disabled"}';;
  qwen35a3)  MODEL=Qwen3.5-35B-A3B;     TP=2; X="--trust-remote-code --language-model-only"; ON='{"enable_thinking": true}'; OFF='{"enable_thinking": false}';;
  *) echo "unknown model short name $SHORT" >&2; exit 1;;
esac
export MODEL TP VLLM_EXTRA=$X CHAT_KWARGS=$([ "$THINK" = 1 ] && echo "$ON" || echo "$OFF")
export TEMP=${TEMP:-1.0} MAXTOK=${MAXTOK:-32768} MAXLEN=${MAXLEN:-49152} CONC=${CONC:-64} NGPU=${NGPU:-8} SHARD=${SHARD:-0} NSHARDS=${NSHARDS:-1}
export QUEUE=${QUEUE:-obsidian-2-p5e.48xlarge-us-east-1-tas} PRIORITY=${PRIORITY:-LOW} IMAGE=${IMAGE:-$R:louislzh-lbr-v1} MAX_RESTARTS=${MAX_RESTARTS:-40}
export QUEUE_PREFIX=${QUEUE_PREFIX:-} JUDGE_IN=${JUDGE_IN:-} IDLE_MIN=${IDLE_MIN:-20} TAKE=${TAKE:-2} DP=${DP:-} GPU_UTIL=${GPU_UTIL:-0.90}
[ "$IDLE_MIN" -le 60 ] || { echo "IDLE_MIN $IDLE_MIN > 60: capped at 60 (platform stops jobs idle ~2 h)" >&2; export IDLE_MIN=60; }
[ -n "$TASKS$QUEUE_PREFIX" ] || { echo "need TASKS or QUEUE_PREFIX" >&2; exit 1; }
[ "$PRIORITY" != HIGH ] || { echo "HIGH priority is not allowed" >&2; exit 1; }
case "$QUEUE" in *pulsar*) echo "pulsar queues are not allowed" >&2; exit 1;; esac
case "$QUEUE" in obsidian-2-p4d.*|obsidian-2-p5e.*|obsidian-2-p6-b200.*|*sonic*|o2-ermis-p6-b200.48xlarge-ap-south-1-nt-tas) ;; *) echo "only the nodepool queues (obsidian-2-<nodepool>) or Sonic's own queues are allowed" >&2; exit 1;; esac
for t in $TASKS; do aws s3 ls "s3://agi-dataprep-us-east-1/louislzh/aime/judge_in/$t.jsonl.gz" >/dev/null || { echo "no task file $t" >&2; exit 1; }; done
case "$QUEUE" in *ap-south-1*) export S3_MODELS=${S3_MODELS:-s3://agi-dataprep-ap-south-1/louislzh};; *) export S3_MODELS=${S3_MODELS:-s3://agi-dataprep-us-east-1/louislzh};; esac
CODE_ID=$(bash rl/kraken/sync_code.sh) || { echo "code sync failed" >&2; exit 1; }
export CODE_ID
envsubst '${NAME} ${CODE_ID} ${MODEL} ${TP} ${TASKS} ${VLLM_EXTRA} ${CHAT_KWARGS} ${MAXTOK} ${MAXLEN} ${TEMP} ${CONC} ${LIMIT} ${SHARD} ${NSHARDS} ${NGPU} ${QUEUE} ${PRIORITY} ${IMAGE} ${MAX_RESTARTS} ${QUEUE_PREFIX} ${JUDGE_IN} ${IDLE_MIN} ${TAKE} ${DP} ${GPU_UTIL} ${S3_MODELS}' \
  < rl/kraken/judge_job.yaml.tmpl > "/tmp/$NAME.yaml"
case "$QUEUE" in *-tas) ;; *) sed -i '/gpuPerReplica/d' "/tmp/$NAME.yaml" ;; esac
echo "submitting $NAME to $QUEUE ($PRIORITY, code $CODE_ID, $MODEL TP=$TP${DP:+ DP=$DP}, ${QUEUE_PREFIX:+queue judge_in/$QUEUE_PREFIX idle-exit ${IDLE_MIN}min }tasks [$TASKS] shard $SHARD/$NSHARDS${LIMIT:+ limit $LIMIT}, chat_kwargs $CHAT_KWARGS, max_tokens $MAXTOK)"
kraken jobs create -p obsidian -i "/tmp/$NAME.yaml"
