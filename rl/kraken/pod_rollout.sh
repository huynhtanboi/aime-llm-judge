#!/usr/bin/env bash
# Pod entry for RL phase 1: one rl/rollout.py process per GPU, shards uploaded to the egress bucket as they finish.
# Needs CODE_ID, MODEL (dir under s3://agi-dataprep-us-east-1/louislzh/lbr/models), TASKS ("name=path ..." relative
# to the repo root), N, MAXTOK, NGPU; optional LIMIT, SEED. Pods read agi-dataprep and write only to the egress bucket.
set -euo pipefail
: "${CODE_ID:?}" "${MODEL:?}" "${TASKS:?}"
export USER=${USER:-louislzh} HOME=${HOME:-/tmp/home}; mkdir -p "$HOME"
W=/tmp/aime; C=$W/code; mkdir -p "$C" "$W/out"
aws s3 cp "s3://agi-dataprep-us-east-1/louislzh/code/aime-$CODE_ID.tar.gz" - | tar -xz -C "$C"
[ "$(head -1 "$C/CODE_ID")" = "$CODE_ID" ] || { echo "code id mismatch" >&2; exit 1; }
cd "$C"
S=s3://agi-dataprep-us-east-1/louislzh
OUT=s3://obsidian-egress-prod-us-east-1/dataprep-output/louislzh/aime/rollouts/${JOB_NAME:?}
NG=${NGPU:-8}

# weights (a base model under $S/lbr/models, or an s3:// checkpoint of an earlier training job) + the vLLM 0.30.0
# wheelhouse used by the LBR runs (pods have no internet); /tmp is RAM on p5en
case "$MODEL" in s3://*) MSRC=$MODEL; MODEL=$(echo "$MODEL" | sed 's|s3://||; s|/|_|g');; *) MSRC=$S/lbr/models/$MODEL;; esac
aws s3 sync "$MSRC" "$W/models/$MODEL" --only-show-errors &
if [ ! -x /tmp/vllm_env/bin/python ]; then
  aws s3 sync "$S/lbr/env/vllm-0.30.0/wheels" /tmp/vllm_wheels --only-show-errors
  python -m venv /tmp/vllm_env && /tmp/vllm_env/bin/pip install -q --no-index --find-links /tmp/vllm_wheels vllm==0.30.0
fi
wait
echo "inputs ready $(date -u +%FT%TZ)"; nvidia-smi -L || true

TASK_ARGS=(); for t in $TASKS; do TASK_ARGS+=(--task "$t"); done
LIM=(); [ -n "${LIMIT:-}" ] && LIM=(--limit "$LIMIT")
pids=()
for i in $(seq 0 $((NG - 1))); do
  CUDA_VISIBLE_DEVICES=$i VLLM_USE_FLASHINFER_SAMPLER=0 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
    /tmp/vllm_env/bin/python rl/rollout.py --model "$W/models/$MODEL" "${TASK_ARGS[@]}" "${LIM[@]}" \
      --out "$W/out" --upload-prefix "$OUT" --n "${N:-16}" --max-tokens "${MAXTOK:-8192}" --seed "${SEED:-0}" \
      --sample-offset "${SAMPLE_OFFSET:-0}" --shard "$i" --num-shards "$NG" > "$W/rollout_g$i.log" 2>&1 &
  pids+=($!)
done
fail=0
for i in "${!pids[@]}"; do
  if wait "${pids[$i]}"; then grep -E '^\[|^META' "$W/rollout_g$i.log" | head -20
  else echo "shard $i failed:"; tail -n 60 "$W/rollout_g$i.log"; fail=1; fi
done
for i in $(seq 0 $((NG - 1))); do aws s3 cp "$W/rollout_g$i.log" "$OUT/logs/rollout_g$i.log" --only-show-errors || true; done
[ "$fail" = 0 ] || exit 1
printf '{"code_id": "%s", "code_git": "%s", "model": "%s", "tasks": "%s", "n": %s, "max_tokens": %s, "seed": %s, "sample_offset": %s, "limit": "%s", "num_shards": %s, "finished": "%s"}\n' \
  "$CODE_ID" "$(sed -n 2p CODE_ID)" "$MSRC" "$TASKS" "${N:-16}" "${MAXTOK:-8192}" "${SEED:-0}" "${SAMPLE_OFFSET:-0}" "${LIMIT:-}" "$NG" "$(date -u +%FT%TZ)" |
  aws s3 cp - "$OUT/DONE.json" --only-show-errors
echo "ROLLOUT_DONE $OUT"
