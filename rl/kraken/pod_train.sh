#!/usr/bin/env bash
# Pod entry for RL phase 2: GRPO on the buffer(s) of ROLLOUT_RUN, then evaluation of the saved checkpoints with
# rl/rollout.py (same prompt and sampling as the buffer), then optionally the next round's buffer (NEXT_ROLLOUT).
# Needs CODE_ID, MODEL, ROLLOUT_RUN, SETTING, NGPU.
#   MODEL        dir under s3://agi-dataprep-us-east-1/louislzh/lbr/models, or an s3:// checkpoint dir of an earlier job
#   ROLLOUT_RUN  one or several rollout run names (space-separated); their train shards are merged by problem
#   TRAIN_ARGS   extra train_grpo.py flags (--labels <files>, --paired, --exclude-truncated, --epochs, --seed, ...)
#   EVAL_N / EVAL_TASKS / EVAL_TAG / EVAL_CKPTS / EVAL_LIMIT   evaluation protocol (see submit_train.sh)
#   TRAIN_JOB    evaluate the checkpoints of an earlier training job instead of training
#   NEXT_ROLLOUT name of a rollout run to generate from the last checkpoint after evaluation (multi-round RL);
#                NEXT_N (16), NEXT_SEED (0), NEXT_TASK (train=rl/data/train_pool.jsonl)
# Writes s3://obsidian-egress-prod-us-east-1/dataprep-output/louislzh/aime/train/$TRAIN_JOB/{metrics.jsonl, train.log,
# ckpt_epoch<k>/, TRAIN_DONE, DONE.json, $EVAL_TAG/ckpt_epoch<k>/, $EVAL_TAG/DONE.json} and
# .../aime/rollouts/$NEXT_ROLLOUT/. A finished training (TRAIN_DONE on S3) is not repeated after a restart.
set -euo pipefail
: "${CODE_ID:?}" "${MODEL:?}" "${ROLLOUT_RUN:?}" "${SETTING:?}" "${JOB_NAME:?}"
export USER=${USER:-louislzh} HOME=${HOME:-/tmp/home}; mkdir -p "$HOME"
W=/tmp/aime; C=$W/code; rm -rf "$W/train" "$W/eval" "$W/rollouts"; mkdir -p "$C" "$W/train"
aws s3 cp "s3://agi-dataprep-us-east-1/louislzh/code/aime-$CODE_ID.tar.gz" - | tar -xz -C "$C"
[ "$(head -1 "$C/CODE_ID")" = "$CODE_ID" ] || { echo "code id mismatch" >&2; exit 1; }
cd "$C"
S=s3://agi-dataprep-us-east-1/louislzh
EG=s3://obsidian-egress-prod-us-east-1/dataprep-output/louislzh/aime
TRAIN_JOB=${TRAIN_JOB:-$JOB_NAME}
OUT=$EG/train/$TRAIN_JOB
NG=${NGPU:-8}
EVAL_TAG=${EVAL_TAG:-eval}
EVAL_TASKS=${EVAL_TASKS:-"eval=data/problems/aime_2024_2026.jsonl eval18=data/problems/aime_2018_2020.jsonl"}
TRAINED=0; aws s3 ls "$OUT/TRAIN_DONE" >/dev/null 2>&1 && TRAINED=1
case "$MODEL" in s3://*) MSRC=$MODEL; MODEL=$(echo "$MODEL" | sed 's|s3://||; s|/|_|g');; *) MSRC=$S/lbr/models/$MODEL;; esac

aws s3 sync "$MSRC" "$W/models/$MODEL" --only-show-errors &
if [ "$TRAINED" != 1 ]; then
  for r in $ROLLOUT_RUN; do
    aws s3 sync "$EG/rollouts/$r/train" "$W/rollouts/$r" --only-show-errors --exclude '*' --include '*.jsonl.gz' &
  done
fi
# One venv for training and evaluation: the vLLM 0.30.0 wheelhouse (torch 2.13, transformers 5.18, Triton 3.7.1) plus
# fla 0.5.2. The image's own env (Triton 3.5.1) cannot train Qwen3.5 on Hopper: fla refuses the gated delta-rule
# backward there (wrong gradients, fla #640). causal-conv1d is absent, so transformers uses its torch conv1d path.
if [ ! -x /tmp/vllm_env/bin/python ]; then
  aws s3 sync "$S/lbr/env/vllm-0.30.0/wheels" /tmp/vllm_wheels --only-show-errors
  python -m venv /tmp/vllm_env && /tmp/vllm_env/bin/pip install -q --no-index --find-links /tmp/vllm_wheels vllm==0.30.0
fi
if ! /tmp/vllm_env/bin/python -c "import fla" 2>/dev/null; then     # a judge pod re-used for training has vllm but no fla
  aws s3 sync "$S/lbr/env/vllm-0.30.0/wheels" /tmp/vllm_wheels --only-show-errors
  aws s3 sync "$S/aime/env/wheels" /tmp/aime_wheels --only-show-errors
  /tmp/vllm_env/bin/pip install -q --no-index --find-links /tmp/vllm_wheels --find-links /tmp/aime_wheels \
    flash-linear-attention==0.5.2 fla-core==0.5.2
fi
wait
echo "inputs ready $(date -u +%FT%TZ)"; nvidia-smi -L || true
PY=/tmp/vllm_env/bin/python
export NCCL_DEBUG=WARN

if [ "$TRAINED" = 1 ]; then
  echo "training of $TRAIN_JOB already finished; fetching checkpoints ${EVAL_CKPTS:-(all)}"
  INC=(); for c in ${EVAL_CKPTS:-ckpt_epoch}; do INC+=(--include "$c*/*"); done
  aws s3 sync "$OUT" "$W/train" --only-show-errors --exclude '*' "${INC[@]}"
else
  echo "buffer: $(find "$W/rollouts" -name '*.jsonl.gz' | wc -l) rollout shards from: $ROLLOUT_RUN"
  $PY -c "import torch, transformers, triton, fla; print('torch', torch.__version__, 'transformers', transformers.__version__, 'triton', triton.__version__, 'fla', fla.__version__, 'gpus', torch.cuda.device_count())"
  set +e
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=8 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 \
    $PY -m torch.distributed.run --standalone --nproc_per_node "$NG" rl/train_grpo.py --model "$W/models/$MODEL" \
      --rollouts "$W/rollouts/*/*.jsonl.gz" --setting "$SETTING" --out "$W/train" ${TRAIN_ARGS:-} 2>&1 | tee "$W/train/train.log"
  rc=${PIPESTATUS[0]}
  set -e
  aws s3 cp "$W/train/train.log" "$OUT/train.log" --only-show-errors || true
  [ -f "$W/train/metrics.jsonl" ] && aws s3 cp "$W/train/metrics.jsonl" "$OUT/metrics.jsonl" --only-show-errors
  [ "$rc" = 0 ] || { echo "training failed (rc $rc)"; exit "$rc"; }
  for d in "$W"/train/ckpt_epoch*; do aws s3 sync "$d" "$OUT/$(basename "$d")" --only-show-errors; done
  date -u +%FT%TZ | aws s3 cp - "$OUT/TRAIN_DONE" --only-show-errors
  printf '{"code_id": "%s", "code_git": "%s", "model": "%s", "rollout_run": "%s", "setting": "%s", "train_args": "%s", "finished": "%s"}\n' \
    "$CODE_ID" "$(sed -n 2p CODE_ID)" "$MSRC" "$ROLLOUT_RUN" "$SETTING" "${TRAIN_ARGS:-}" "$(date -u +%FT%TZ)" |
    aws s3 cp - "$OUT/DONE.json" --only-show-errors
  echo "training done $(date -u +%FT%TZ)"
fi

# ----- shared: run rl/rollout.py on all GPUs for one model and upload to a prefix -----
run_rollouts() {   # model_dir upload_prefix n seed sample_offset log_tag task_args...
  local md=$1 up=$2 n=$3 seed=$4 off=$5 tag=$6; shift 6
  local pids=() fail=0 i
  for i in $(seq 0 $((NG - 1))); do
    CUDA_VISIBLE_DEVICES=$i VLLM_USE_FLASHINFER_SAMPLER=0 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
      $PY rl/rollout.py --model "$md" "$@" --out "$W/gen/$tag" --upload-prefix "$up" --n "$n" --max-tokens 8192 \
        --seed "$seed" --sample-offset "$off" --shard "$i" --num-shards "$NG" > "$W/${tag}_g$i.log" 2>&1 &
    pids+=($!)
  done
  for i in "${!pids[@]}"; do
    wait "${pids[$i]}" || { echo "$tag shard $i failed:"; tail -n 40 "$W/${tag}_g$i.log"; fail=1; }
  done
  for i in $(seq 0 $((NG - 1))); do aws s3 cp "$W/${tag}_g$i.log" "$up/logs/g$i.log" --only-show-errors || true; done
  grep -h -E '^\[' "$W/${tag}"_g*.log || true
  return $fail
}

# ----- evaluation of each checkpoint -----
TASK_ARGS=(); for t in $EVAL_TASKS; do TASK_ARGS+=(--task "$t"); done
LIM=(); [ -n "${EVAL_LIMIT:-}" ] && LIM=(--limit "$EVAL_LIMIT")
LAST=""
for d in "$W"/train/ckpt_epoch*; do
  name=$(basename "$d"); LAST=$d
  if [ -n "${EVAL_CKPTS:-}" ]; then case " $EVAL_CKPTS " in *" $name "*) ;; *) continue;; esac; fi
  run_rollouts "$d" "$OUT/$EVAL_TAG/$name" "${EVAL_N:-16}" 0 0 "eval_$name" "${TASK_ARGS[@]}" "${LIM[@]}" || exit 1
done
printf '{"code_id": "%s", "code_git": "%s", "model": "%s", "train_job": "%s", "eval_tasks": "%s", "eval_n": %s, "eval_ckpts": "%s", "finished": "%s"}\n' \
  "$CODE_ID" "$(sed -n 2p CODE_ID)" "$MSRC" "$TRAIN_JOB" "$EVAL_TASKS" "${EVAL_N:-16}" "${EVAL_CKPTS:-all}" "$(date -u +%FT%TZ)" |
  aws s3 cp - "$OUT/$EVAL_TAG/DONE.json" --only-show-errors
echo "TRAIN_EVAL_DONE $OUT/$EVAL_TAG"

# ----- next round's buffer from the last checkpoint (multi-round RL) -----
if [ -n "${NEXT_ROLLOUT:-}" ]; then
  NOUT=$EG/rollouts/$NEXT_ROLLOUT
  run_rollouts "$LAST" "$NOUT" "${NEXT_N:-16}" "${NEXT_SEED:-0}" 0 "next" --task "${NEXT_TASK:-train=rl/data/train_pool.jsonl}" || exit 1
  printf '{"code_id": "%s", "code_git": "%s", "model": "%s", "tasks": "%s", "n": %s, "max_tokens": 8192, "seed": %s, "sample_offset": 0, "limit": "", "num_shards": %s, "finished": "%s"}\n' \
    "$CODE_ID" "$(sed -n 2p CODE_ID)" "$OUT/$(basename "$LAST")" "${NEXT_TASK:-train=rl/data/train_pool.jsonl}" "${NEXT_N:-16}" "${NEXT_SEED:-0}" "$NG" "$(date -u +%FT%TZ)" |
    aws s3 cp - "$NOUT/DONE.json" --only-show-errors
  echo "NEXT_ROLLOUT_DONE $NOUT"
fi
