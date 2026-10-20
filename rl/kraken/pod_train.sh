#!/usr/bin/env bash
# Pod entry for RL phase 2: GRPO on the buffer of rollout run ROLLOUT_RUN, then evaluation of every saved checkpoint on
# AIME 2024-2026 with rl/rollout.py. Needs CODE_ID, MODEL, ROLLOUT_RUN, SETTING, NGPU; optional TRAIN_ARGS (extra
# train_grpo.py flags), EVAL_N (rollouts per eval problem, default 16), EVAL_LIMIT (first L eval problems).
# Writes s3://obsidian-egress-prod-us-east-1/dataprep-output/louislzh/aime/train/$JOB_NAME/{metrics.jsonl, train.log,
# ckpt_epoch<k>/, eval/ckpt_epoch<k>/, TRAIN_DONE, DONE.json}. After a restart a finished training is not repeated.
set -euo pipefail
: "${CODE_ID:?}" "${MODEL:?}" "${ROLLOUT_RUN:?}" "${SETTING:?}" "${JOB_NAME:?}"
export USER=${USER:-louislzh} HOME=${HOME:-/tmp/home}; mkdir -p "$HOME"
W=/tmp/aime; C=$W/code; rm -rf "$W/train"; mkdir -p "$C" "$W/train"
aws s3 cp "s3://agi-dataprep-us-east-1/louislzh/code/aime-$CODE_ID.tar.gz" - | tar -xz -C "$C"
[ "$(head -1 "$C/CODE_ID")" = "$CODE_ID" ] || { echo "code id mismatch" >&2; exit 1; }
cd "$C"
S=s3://agi-dataprep-us-east-1/louislzh
EG=s3://obsidian-egress-prod-us-east-1/dataprep-output/louislzh/aime
OUT=$EG/train/$JOB_NAME
NG=${NGPU:-8}

aws s3 sync "$S/lbr/models/$MODEL" "$W/models/$MODEL" --only-show-errors &
aws s3 sync "$EG/rollouts/$ROLLOUT_RUN/train" "$W/rollouts/train" --only-show-errors --exclude '*' --include '*.jsonl.gz' &
# One venv for training and evaluation: the vLLM 0.30.0 wheelhouse (torch 2.13, transformers 5.18, Triton 3.7.1) plus
# fla 0.5.2. The image's own env (Triton 3.5.1) cannot train Qwen3.5 on Hopper: fla refuses the gated delta-rule
# backward there (wrong gradients, fla #640). causal-conv1d is absent, so transformers uses its torch conv1d path.
if [ ! -x /tmp/vllm_env/bin/python ]; then
  aws s3 sync "$S/lbr/env/vllm-0.30.0/wheels" /tmp/vllm_wheels --only-show-errors
  aws s3 sync "$S/aime/env/wheels" /tmp/aime_wheels --only-show-errors
  python -m venv /tmp/vllm_env && /tmp/vllm_env/bin/pip install -q --no-index --find-links /tmp/vllm_wheels vllm==0.30.0
  /tmp/vllm_env/bin/pip install -q --no-index --find-links /tmp/vllm_wheels --find-links /tmp/aime_wheels \
    flash-linear-attention==0.5.2 fla-core==0.5.2
fi
wait
echo "inputs ready $(date -u +%FT%TZ): $(ls "$W/rollouts/train" | wc -l) rollout shards"; nvidia-smi -L || true
PY=/tmp/vllm_env/bin/python
export NCCL_DEBUG=WARN

if aws s3 ls "$OUT/TRAIN_DONE" >/dev/null 2>&1; then
  echo "training already finished; fetching checkpoints"
  aws s3 sync "$OUT" "$W/train" --only-show-errors --exclude 'eval/*'
else
  $PY -c "import torch, transformers, triton, fla; print('torch', torch.__version__, 'transformers', transformers.__version__, 'triton', triton.__version__, 'fla', fla.__version__, 'gpus', torch.cuda.device_count())"
  set +e
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=8 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 \
    $PY -m torch.distributed.run --standalone --nproc_per_node "$NG" rl/train_grpo.py --model "$W/models/$MODEL" \
      --rollouts "$W/rollouts/train/*.jsonl.gz" --setting "$SETTING" --out "$W/train" ${TRAIN_ARGS:-} 2>&1 | tee "$W/train/train.log"
  rc=${PIPESTATUS[0]}
  set -e
  aws s3 cp "$W/train/train.log" "$OUT/train.log" --only-show-errors || true
  [ -f "$W/train/metrics.jsonl" ] && aws s3 cp "$W/train/metrics.jsonl" "$OUT/metrics.jsonl" --only-show-errors
  [ "$rc" = 0 ] || { echo "training failed (rc $rc)"; exit "$rc"; }
  for d in "$W"/train/ckpt_epoch*; do aws s3 sync "$d" "$OUT/$(basename "$d")" --only-show-errors; done
  date -u +%FT%TZ | aws s3 cp - "$OUT/TRAIN_DONE" --only-show-errors
  echo "training done $(date -u +%FT%TZ)"
fi

# ----- evaluation of each checkpoint (same prompt and sampling as rl/rollout.py) -----
LIM=(); [ -n "${EVAL_LIMIT:-}" ] && LIM=(--limit "$EVAL_LIMIT")
for d in "$W"/train/ckpt_epoch*; do
  name=$(basename "$d"); pids=()
  for i in $(seq 0 $((NG - 1))); do
    CUDA_VISIBLE_DEVICES=$i VLLM_USE_FLASHINFER_SAMPLER=0 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
      /tmp/vllm_env/bin/python rl/rollout.py --model "$d" --task eval=data/problems/aime_2024_2026.jsonl "${LIM[@]}" \
        --out "$W/eval/$name" --upload-prefix "$OUT/eval/$name" --n "${EVAL_N:-16}" --max-tokens 8192 \
        --shard "$i" --num-shards "$NG" > "$W/eval_${name}_g$i.log" 2>&1 &
    pids+=($!)
  done
  fail=0
  for i in "${!pids[@]}"; do
    wait "${pids[$i]}" || { echo "eval $name shard $i failed:"; tail -n 40 "$W/eval_${name}_g$i.log"; fail=1; }
  done
  for i in $(seq 0 $((NG - 1))); do aws s3 cp "$W/eval_${name}_g$i.log" "$OUT/eval/$name/logs/g$i.log" --only-show-errors || true; done
  [ "$fail" = 0 ] || exit 1
  grep -h -E '^\[eval\]' "$W"/eval_"${name}"_g*.log || true
done
printf '{"code_id": "%s", "code_git": "%s", "model": "%s", "rollout_run": "%s", "setting": "%s", "train_args": "%s", "finished": "%s"}\n' \
  "$CODE_ID" "$(sed -n 2p CODE_ID)" "$MODEL" "$ROLLOUT_RUN" "$SETTING" "${TRAIN_ARGS:-}" "$(date -u +%FT%TZ)" |
  aws s3 cp - "$OUT/DONE.json" --only-show-errors
echo "TRAIN_EVAL_DONE $OUT"
