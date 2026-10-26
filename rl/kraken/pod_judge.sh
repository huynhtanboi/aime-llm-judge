#!/usr/bin/env bash
# Pod entry for the on-cluster LLM judge: start vLLM server(s) for MODEL once, then judge shard SHARD/NSHARDS of task
# files. Two ways to name the work:
#   TASKS="a b"        fixed list of task files (s3://agi-dataprep-us-east-1/louislzh/aime/judge_in/<name>.jsonl.gz)
#   QUEUE_PREFIX=q1    persistent worker: every minute list s3://.../aime/judge_in/q1/*.jsonl.gz, judge every file not
#                      yet finished by this worker (all pending files in ONE request pool), repeat; exit after IDLE_MIN
#                      minutes (default 20) without new work. New task files can be dropped into the prefix while the
#                      workers run, so the 526 GB model is loaded once per worker instead of once per batch.
# Needs CODE_ID, MODEL, TP, NGPU, JOB_NAME and TASKS or QUEUE_PREFIX; optional SHARD (0), NSHARDS (1), VLLM_EXTRA,
# CHAT_KWARGS (json), MAXTOK, MAXLEN, TEMP, CONC, LIMIT, IDLE_MIN.
# Output per task file: .../aime/judge_out/$JOB_NAME/<task>/verdicts.jsonl (+ SHARD_DONE marker, logs/, DONE.json at the end).
# GPU idle time is limited to the model download + load at start (S3 download with 64 parallel streams).
set -euo pipefail
: "${CODE_ID:?}" "${MODEL:?}" "${TP:?}" "${JOB_NAME:?}"
[ -n "${TASKS:-}${QUEUE_PREFIX:-}" ] || { echo "need TASKS or QUEUE_PREFIX" >&2; exit 1; }
export USER=${USER:-louislzh} HOME=${HOME:-/tmp/home}; mkdir -p "$HOME"
aws configure set default.s3.max_concurrent_requests 64
aws configure set default.s3.max_queue_size 10000
W=/tmp/aime; C=$W/code; V=$W/judge; mkdir -p "$C" "$V"
aws s3 cp "s3://agi-dataprep-us-east-1/louislzh/code/aime-$CODE_ID.tar.gz" - | tar -xz -C "$C"
[ "$(head -1 "$C/CODE_ID")" = "$CODE_ID" ] || { echo "code id mismatch" >&2; exit 1; }
cd "$C"
S=s3://agi-dataprep-us-east-1/louislzh
IN=$S/aime/judge_in${QUEUE_PREFIX:+/$QUEUE_PREFIX}
OUT=s3://obsidian-egress-prod-us-east-1/dataprep-output/louislzh/aime/judge_out/$JOB_NAME
NG=${NGPU:-8}; NS=$((NG / TP)); SHARD=${SHARD:-0}; NSHARDS=${NSHARDS:-1}; IDLE_MIN=${IDLE_MIN:-20}

t0=$(date +%s)
aws s3 sync "$S/lbr/models/$MODEL" "$W/models/$MODEL" --only-show-errors &
if [ ! -x /tmp/vllm_env/bin/python ]; then
  aws s3 sync "$S/lbr/env/vllm-0.30.0/wheels" /tmp/vllm_wheels --only-show-errors
  python -m venv /tmp/vllm_env && /tmp/vllm_env/bin/pip install -q --no-index --find-links /tmp/vllm_wheels vllm==0.30.0
fi
wait
echo "inputs ready $(date -u +%FT%TZ) (+$(( $(date +%s) - t0 ))s)"; nvidia-smi -L || true
PY=/tmp/vllm_env/bin/python

for i in $(seq 0 $((NS - 1))); do
  CUDA_VISIBLE_DEVICES=$(seq -s, $((i * TP)) $((i * TP + TP - 1))) VLLM_USE_FLASHINFER_SAMPLER=0 HF_HUB_OFFLINE=1 \
    /tmp/vllm_env/bin/vllm serve "$W/models/$MODEL" --served-model-name judge --port $((8100 + i)) \
      --tensor-parallel-size "$TP" --gpu-memory-utilization 0.90 --max-model-len "${MAXLEN:-49152}" \
      ${VLLM_EXTRA:---trust-remote-code} > "$W/vllm_g$i.log" 2>&1 &
done
for i in $(seq 0 $((NS - 1))); do        # large models load for a long time: wait up to 60 min
  for k in $(seq 1 360); do $PY -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:$((8100 + i))/health', timeout=5)" 2>/dev/null && break; sleep 10; done
  $PY -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:$((8100 + i))/health', timeout=5)" || { tail -n 60 "$W/vllm_g$i.log"; exit 1; }
done
echo "vllm servers up $(date -u +%FT%TZ) (+$(( $(date +%s) - t0 ))s)"
find "$W/models/$MODEL" -name "*.safetensors" -delete   # weights are on the GPUs now; /tmp is RAM

URLS=$(for i in $(seq 0 $((NS - 1))); do printf 'http://127.0.0.1:%d ' $((8100 + i)); done)
KW=(); [ -n "${CHAT_KWARGS:-}" ] && KW=(--chat-kwargs "$CHAT_KWARGS")
LIM=(); [ -n "${LIMIT:-}" ] && LIM=(--limit "$LIMIT")
( while sleep 300; do for f in "$V"/*.verdicts.jsonl; do [ -f "$f" ] || continue; t=$(basename "$f" .verdicts.jsonl); aws s3 cp "$f" "$OUT/$t/verdicts.jsonl" --only-show-errors 2>/dev/null || true; done; done ) &
UP=$!
trap 'kill $UP 2>/dev/null || true' EXIT

list_tasks() {   # names of the task files to consider, in order
  if [ -n "${QUEUE_PREFIX:-}" ]; then
    { aws s3 ls "$IN/" 2>/dev/null || true; } | awk '{print $4}' | { grep '\.jsonl\.gz$' || true; } | sed 's/\.jsonl\.gz$//' | sort
  else
    for t in $TASKS; do echo "$t"; done
  fi
}

declare -A FINISHED
idle=0; n_done=0
while :; do
  pending=()
  for t in $(list_tasks); do
    [ -n "${FINISHED[$t]:-}" ] && continue
    if aws s3 ls "$OUT/$t/SHARD_DONE" >/dev/null 2>&1; then FINISHED[$t]=1; continue; fi   # finished before a restart
    pending+=("$t")
  done
  if [ ${#pending[@]} = 0 ]; then
    [ -n "${QUEUE_PREFIX:-}" ] || break
    idle=$((idle + 1)); [ $idle -ge $IDLE_MIN ] && { echo "no new work for $IDLE_MIN min, exiting $(date -u +%FT%TZ)"; break; }
    sleep 60; continue
  fi
  idle=0
  files=()
  for t in "${pending[@]}"; do
    aws s3 cp "$IN/$t.jsonl.gz" "$V/$t.jsonl.gz" --only-show-errors
    aws s3 cp "$OUT/$t/verdicts.jsonl" "$V/$t.verdicts.jsonl" --only-show-errors 2>/dev/null || true   # resume
    files+=("$V/$t.jsonl.gz")
  done
  echo "judging ${#pending[@]} file(s): ${pending[*]} $(date -u +%FT%TZ)"
  set +e
  $PY rl/judge_vllm.py --tasks "${files[@]}" --out-dir "$V" --urls $URLS "${KW[@]}" "${LIM[@]}" \
    --shard "$SHARD" --num-shards "$NSHARDS" --retry-failed \
    --concurrency "${CONC:-64}" --max-tokens "${MAXTOK:-32768}" --temperature "${TEMP:-1.0}" 2>&1 | tee -a "$V/judge.log"
  rc=${PIPESTATUS[0]}
  set -e
  for t in "${pending[@]}"; do
    aws s3 cp "$V/$t.verdicts.jsonl" "$OUT/$t/verdicts.jsonl" --only-show-errors
  done
  aws s3 cp "$V/judge.log" "$OUT/logs/judge.log" --only-show-errors || true
  [ "$rc" = 0 ] || { echo "judge client failed (rc $rc)"; exit "$rc"; }
  for t in "${pending[@]}"; do
    echo "$(date -u +%FT%TZ)" | aws s3 cp - "$OUT/$t/SHARD_DONE" --only-show-errors
    FINISHED[$t]=1; n_done=$((n_done + 1))
    echo "TASK_DONE $t $(date -u +%FT%TZ)"
  done
done
for i in $(seq 0 $((NS - 1))); do aws s3 cp "$W/vllm_g$i.log" "$OUT/logs/vllm_g$i.log" --only-show-errors || true; done
printf '{"code_id": "%s", "code_git": "%s", "model": "%s", "tp": %s, "tasks": "%s", "queue_prefix": "%s", "files_done": %s, "shard": %s, "nshards": %s, "chat_kwargs": %s, "max_tokens": %s, "temperature": %s, "finished": "%s"}\n' \
  "$CODE_ID" "$(sed -n 2p CODE_ID)" "$MODEL" "$TP" "${TASKS:-}" "${QUEUE_PREFIX:-}" "$n_done" "$SHARD" "$NSHARDS" "${CHAT_KWARGS:-null}" "${MAXTOK:-32768}" "${TEMP:-1.0}" "$(date -u +%FT%TZ)" |
  aws s3 cp - "$OUT/DONE.json" --only-show-errors
echo "JUDGE_DONE $OUT"
