#!/usr/bin/env bash
# Pod entry for the on-cluster LLM judge: start vLLM server(s) for MODEL, then judge shard SHARD/NSHARDS of each task
# file in TASKS (space-separated names under s3://agi-dataprep-us-east-1/louislzh/aime/judge_in/), in order.
# Needs CODE_ID, MODEL, TP, TASKS, NGPU; optional SHARD (0), NSHARDS (1), VLLM_EXTRA, CHAT_KWARGS (json), MAXTOK, MAXLEN,
# TEMP, CONC, LIMIT.  Output per task file: .../aime/judge_out/$JOB_NAME/<task>/verdicts.jsonl (+ logs/, DONE.json at the end).
# (Pattern: LBR kraken/og_v2_pod.sh vLLM mode: wheelhouse vLLM 0.30.0, one server per TP GPUs, /tmp is RAM.)
set -euo pipefail
: "${CODE_ID:?}" "${MODEL:?}" "${TP:?}" "${TASKS:?}" "${JOB_NAME:?}"
export USER=${USER:-louislzh} HOME=${HOME:-/tmp/home}; mkdir -p "$HOME"
W=/tmp/aime; C=$W/code; mkdir -p "$C" "$W/judge"
aws s3 cp "s3://agi-dataprep-us-east-1/louislzh/code/aime-$CODE_ID.tar.gz" - | tar -xz -C "$C"
[ "$(head -1 "$C/CODE_ID")" = "$CODE_ID" ] || { echo "code id mismatch" >&2; exit 1; }
cd "$C"
S=s3://agi-dataprep-us-east-1/louislzh
OUT=s3://obsidian-egress-prod-us-east-1/dataprep-output/louislzh/aime/judge_out/$JOB_NAME
NG=${NGPU:-8}; NS=$((NG / TP)); SHARD=${SHARD:-0}; NSHARDS=${NSHARDS:-1}

aws s3 sync "$S/lbr/models/$MODEL" "$W/models/$MODEL" --only-show-errors &
for t in $TASKS; do
  aws s3 cp "$S/aime/judge_in/$t.jsonl.gz" "$W/judge/$t.jsonl.gz" --only-show-errors &
  aws s3 cp "$OUT/$t/verdicts.jsonl" "$W/judge/$t.verdicts.jsonl" --only-show-errors 2>/dev/null || true   # resume
done
if [ ! -x /tmp/vllm_env/bin/python ]; then
  aws s3 sync "$S/lbr/env/vllm-0.30.0/wheels" /tmp/vllm_wheels --only-show-errors
  python -m venv /tmp/vllm_env && /tmp/vllm_env/bin/pip install -q --no-index --find-links /tmp/vllm_wheels vllm==0.30.0
fi
wait
echo "inputs ready $(date -u +%FT%TZ)"; nvidia-smi -L || true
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
echo "vllm servers up $(date -u +%FT%TZ)"
find "$W/models/$MODEL" -name "*.safetensors" -delete   # weights are on the GPUs now; /tmp is RAM

URLS=$(for i in $(seq 0 $((NS - 1))); do printf 'http://127.0.0.1:%d ' $((8100 + i)); done)
KW=(); [ -n "${CHAT_KWARGS:-}" ] && KW=(--chat-kwargs "$CHAT_KWARGS")
LIM=(); [ -n "${LIMIT:-}" ] && LIM=(--limit "$LIMIT")
for t in $TASKS; do
  V="$W/judge/$t.verdicts.jsonl"
  ( while sleep 300; do aws s3 cp "$V" "$OUT/$t/verdicts.jsonl" --only-show-errors 2>/dev/null || true; done ) &
  UP=$!
  set +e
  $PY rl/judge_vllm.py --tasks "$W/judge/$t.jsonl.gz" --out "$V" --urls $URLS "${KW[@]}" "${LIM[@]}" \
    --shard "$SHARD" --num-shards "$NSHARDS" --retry-failed \
    --concurrency "${CONC:-64}" --max-tokens "${MAXTOK:-32768}" --temperature "${TEMP:-1.0}" 2>&1 | tee "$W/judge/$t.log"
  rc=${PIPESTATUS[0]}
  set -e
  kill $UP 2>/dev/null || true
  aws s3 cp "$V" "$OUT/$t/verdicts.jsonl" --only-show-errors
  aws s3 cp "$W/judge/$t.log" "$OUT/$t/logs/judge.log" --only-show-errors || true
  [ "$rc" = 0 ] || { echo "judge client failed on $t (rc $rc)"; exit "$rc"; }
  echo "TASK_DONE $t $(date -u +%FT%TZ)"
done
for i in $(seq 0 $((NS - 1))); do aws s3 cp "$W/vllm_g$i.log" "$OUT/logs/vllm_g$i.log" --only-show-errors || true; done
printf '{"code_id": "%s", "code_git": "%s", "model": "%s", "tp": %s, "tasks": "%s", "shard": %s, "nshards": %s, "chat_kwargs": %s, "max_tokens": %s, "temperature": %s, "finished": "%s"}\n' \
  "$CODE_ID" "$(sed -n 2p CODE_ID)" "$MODEL" "$TP" "$TASKS" "$SHARD" "$NSHARDS" "${CHAT_KWARGS:-null}" "${MAXTOK:-32768}" "${TEMP:-1.0}" "$(date -u +%FT%TZ)" |
  aws s3 cp - "$OUT/DONE.json" --only-show-errors
echo "JUDGE_DONE $OUT"
