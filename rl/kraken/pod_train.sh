#!/usr/bin/env bash
# Pod entry for RL phase 2: GRPO on the buffer of rollout run ROLLOUT_RUN, then evaluation of the saved checkpoints
# with rl/rollout.py (same prompt and sampling as the buffer). Needs CODE_ID, MODEL, ROLLOUT_RUN, SETTING, NGPU;
# optional TRAIN_ARGS (extra train_grpo.py flags), EVAL_N (rollouts per eval problem), EVAL_TASKS ("name=path ..."),
# EVAL_TAG (output dir of this evaluation protocol), EVAL_CKPTS (checkpoint names to evaluate, default all),
# EVAL_LIMIT (first L eval problems), TRAIN_JOB (evaluate the checkpoints of an earlier training job instead).
# Writes s3://obsidian-egress-prod-us-east-1/dataprep-output/louislzh/aime/train/$TRAIN_JOB/{metrics.jsonl, train.log,
# ckpt_epoch<k>/, TRAIN_DONE, DONE.json, $EVAL_TAG/ckpt_epoch<k>/, $EVAL_TAG/DONE.json}.
# A finished training (TRAIN_DONE on S3) is not repeated after a restart or in an evaluation-only job.
set -euo pipefail
: "${CODE_ID:?}" "${MODEL:?}" "${ROLLOUT_RUN:?}" "${SETTING:?}" "${JOB_NAME:?}"
export USER=${USER:-louislzh} HOME=${HOME:-/tmp/home}; mkdir -p "$HOME"
W=/tmp/aime; C=$W/code; rm -rf "$W/train" "$W/eval"; mkdir -p "$C" "$W/train"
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

aws s3 sync "$S/lbr/models/$MODEL" "$W/models/$MODEL" --only-show-errors &
[ "$TRAINED" = 1 ] ||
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
echo "inputs ready $(date -u +%FT%TZ)"; nvidia-smi -L || true
PY=/tmp/vllm_env/bin/python
export NCCL_DEBUG=WARN

if [ "$TRAINED" = 1 ]; then
  echo "training of $TRAIN_JOB already finished; fetching checkpoints ${EVAL_CKPTS:-(all)}"
  INC=(); for c in ${EVAL_CKPTS:-ckpt_epoch}; do INC+=(--include "$c*/*"); done
  aws s3 sync "$OUT" "$W/train" --only-show-errors --exclude '*' "${INC[@]}"
else
  echo "buffer: $(ls "$W/rollouts/train" | wc -l) rollout shards"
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
  printf '{"code_id": "%s", "code_git": "%s", "model": "%s", "rollout_run": "%s", "setting": "%s", "train_args": "%s", "finished": "%s"}\n' \
    "$CODE_ID" "$(sed -n 2p CODE_ID)" "$MODEL" "$ROLLOUT_RUN" "$SETTING" "${TRAIN_ARGS:-}" "$(date -u +%FT%TZ)" |
    aws s3 cp - "$OUT/DONE.json" --only-show-errors
  echo "training done $(date -u +%FT%TZ)"
fi

# ----- evaluation of each checkpoint -----
TASK_ARGS=(); for t in $EVAL_TASKS; do TASK_ARGS+=(--task "$t"); done
LIM=(); [ -n "${EVAL_LIMIT:-}" ] && LIM=(--limit "$EVAL_LIMIT")
for d in "$W"/train/ckpt_epoch*; do
  name=$(basename "$d")
  if [ -n "${EVAL_CKPTS:-}" ]; then case " $EVAL_CKPTS " in *" $name "*) ;; *) continue;; esac; fi
  pids=()
  for i in $(seq 0 $((NG - 1))); do
    CUDA_VISIBLE_DEVICES=$i VLLM_USE_FLASHINFER_SAMPLER=0 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
      $PY rl/rollout.py --model "$d" "${TASK_ARGS[@]}" "${LIM[@]}" \
        --out "$W/eval/$name" --upload-prefix "$OUT/$EVAL_TAG/$name" --n "${EVAL_N:-16}" --max-tokens 8192 \
        --shard "$i" --num-shards "$NG" > "$W/eval_${name}_g$i.log" 2>&1 &
    pids+=($!)
  done
  fail=0
  for i in "${!pids[@]}"; do
    wait "${pids[$i]}" || { echo "eval $name shard $i failed:"; tail -n 40 "$W/eval_${name}_g$i.log"; fail=1; }
  done
  for i in $(seq 0 $((NG - 1))); do aws s3 cp "$W/eval_${name}_g$i.log" "$OUT/$EVAL_TAG/$name/logs/g$i.log" --only-show-errors || true; done
  [ "$fail" = 0 ] || exit 1
  grep -h -E '^\[eval' "$W"/eval_"${name}"_g*.log || true
done
printf '{"code_id": "%s", "code_git": "%s", "model": "%s", "train_job": "%s", "eval_tasks": "%s", "eval_n": %s, "eval_ckpts": "%s", "finished": "%s"}\n' \
  "$CODE_ID" "$(sed -n 2p CODE_ID)" "$MODEL" "$TRAIN_JOB" "$EVAL_TASKS" "${EVAL_N:-16}" "${EVAL_CKPTS:-all}" "$(date -u +%FT%TZ)" |
  aws s3 cp - "$OUT/$EVAL_TAG/DONE.json" --only-show-errors
echo "TRAIN_EVAL_DONE $OUT/$EVAL_TAG"
