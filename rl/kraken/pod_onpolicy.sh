#!/usr/bin/env bash
# Pod entry for on-policy GRPO (rl/train_onpolicy.py), one node. Needs CODE_ID, MODEL, RULE, JOB_NAME; optional
# TRAIN_ARGS (extra flags), NGPU (8), SEED (0), RESUME_JOB (an earlier job whose latest checkpoint to continue from when
# this job has none yet). Resumes from the latest ckpt_step<k> under the job's S3 prefix.
# Output: s3://obsidian-egress-prod-us-east-1/dataprep-output/louislzh/aime/train/$JOB_NAME/{metrics.jsonl,
# eval32/step<k>/<task>/shard_*.jsonl.gz, ckpt_step<k>/, train.log, TRAIN_DONE, DONE.json}
set -euo pipefail
: "${CODE_ID:?}" "${MODEL:?}" "${RULE:?}" "${JOB_NAME:?}"
export USER=${USER:-louislzh} HOME=${HOME:-/tmp/home}; mkdir -p "$HOME"
aws configure set default.s3.max_concurrent_requests 64
W=/tmp/aime; C=$W/code; rm -rf "$W/train"; mkdir -p "$C" "$W/train"
OUT=s3://obsidian-egress-prod-us-east-1/dataprep-output/louislzh/aime/train/$JOB_NAME
[ -n "${RESUME_JOB:-}" ] && echo "$RESUME_JOB" | aws s3 cp - "$OUT/PREV_JOB" --only-show-errors   # chain marker, written before anything slow
S=${S3_MODELS:-s3://agi-dataprep-us-east-1/louislzh}   # models + wheels; an ap-south-1 mirror (agi-dataprep-ap-south-1) for the B200 queue
S_US=s3://agi-dataprep-us-east-1/louislzh
aws s3 cp "$S/code/aime-$CODE_ID.tar.gz" - | tar -xz -C "$C"
[ "$(head -1 "$C/CODE_ID")" = "$CODE_ID" ] || { echo "code id mismatch" >&2; exit 1; }
cd "$C"
OUT=s3://obsidian-egress-prod-us-east-1/dataprep-output/louislzh/aime/train/$JOB_NAME
NG=${NGPU:-8}
if aws s3 ls "$OUT/TRAIN_DONE" >/dev/null 2>&1; then echo "$JOB_NAME already finished"; exit 0; fi

aws s3 sync "$S/lbr/models/$MODEL" "$W/models/$MODEL" --only-show-errors &
if [ ! -x /tmp/vllm_env/bin/python ]; then
  aws s3 sync "$S/lbr/env/vllm-0.30.0/wheels" /tmp/vllm_wheels --only-show-errors
  aws s3 sync "$S/aime/env/wheels" /tmp/aime_wheels --only-show-errors
  python -m venv /tmp/vllm_env && /tmp/vllm_env/bin/pip install -q --no-index --find-links /tmp/vllm_wheels vllm==0.30.0
  /tmp/vllm_env/bin/pip install -q --no-index --find-links /tmp/vllm_wheels --find-links /tmp/aime_wheels \
    flash-linear-attention==0.5.2 fla-core==0.5.2
fi
wait
# resume: latest checkpoint on S3 under this job, else under RESUME_JOB (a preempted-to-death predecessor)
latest() { aws s3 ls "$1/" 2>/dev/null | awk '{print $2}' | grep -oE 'ckpt_step[0-9]+' | sed 's/ckpt_step//' | sort -n | tail -1 || true; }
SRC=$OUT; last=$(latest "$OUT")
RESUME=()
# RESUME_JOB may itself have resumed from an earlier job without saving a checkpoint (exited while the judge worked):
# walk the chain through PREV_JOB markers until a checkpoint is found, collecting every ancestor's saved chunks and the
# run tag (judge task prefix). 11/11: without this, three runs restarted from step 0 and re-sampled chunks whose judge
# tasks were already done, so old verdicts were applied to new rollouts.
# chunks: always collect the chain's saved chunks (own prefix first; a same-name restart lost /tmp but may still be waiting on a
# chunk an ancestor sampled), stopping at the ancestor that holds the checkpoint we resume from
aws s3 sync "$OUT/chunks" "$W/train/chunks" --only-show-errors 2>/dev/null || true
prev=${RESUME_JOB:-$(aws s3 cp "$OUT/PREV_JOB" - 2>/dev/null || true)}; hops=0; found=$last
while [ -n "$prev" ] && [ $hops -lt 50 ]; do
  P=s3://obsidian-egress-prod-us-east-1/dataprep-output/louislzh/aime/train/$prev; l=$(latest "$P")
  aws s3 sync "$P/chunks" "$W/train/chunks" --only-show-errors 2>/dev/null || true
  RUN_TAG=${RUN_TAG:-$(aws s3 cp "$P/RUN_TAG" - 2>/dev/null || true)}
  echo "chain: $prev has ${l:+ckpt_step$l}${l:-no checkpoint}"
  if [ -z "$found" ] && [ -n "$l" ]; then SRC=$P; last=$l; found=1; fi
  [ -n "$found" ] && break
  prev=$(aws s3 cp "$P/PREV_JOB" - 2>/dev/null || true); hops=$((hops + 1))
done
ls "$W/train/chunks" 2>/dev/null | tr '\n' ' ' | sed 's/^/saved chunks: /'; echo
if [ -n "${RESUME_JOB:-}" ]; then
  # a resumed run must find a checkpoint and a run tag somewhere in its chain; starting from step 0 under a new tag would be a
  # different experiment (11/11: two jobs did exactly that after their predecessor was stopped before it wrote PREV_JOB)
  if [ -z "$last" ] || [ -z "${RUN_TAG:-}" ]; then
    [ "${ALLOW_FRESH:-0}" = 1 ] || { echo "RESUME_JOB=$RESUME_JOB: no checkpoint (${last:-none}) or run tag (${RUN_TAG:-none}) found in the chain; refusing to start from scratch (set ALLOW_FRESH=1 to override)" >&2; exit 1; }
    RUN_TAG=${RUN_TAG:-$RESUME_JOB}
  fi
  RESUME+=(--run-tag "$RUN_TAG")
  [ -z "$last" ] && last=0
fi
# branch (11/17): start a NEW run -- own run tag, freshly sampled chunks -- from a specific checkpoint of another job,
# BRANCH_FROM=<job>:<step> (partial credit for 48 steps, then clean_pen). Applies only while this job has no checkpoint of its own;
# after a preemption it resumes from its own ckpt like any other run.
BRANCH_STEP=
if [ -n "${BRANCH_FROM:-}" ] && [ -z "$last" ]; then
  bj=${BRANCH_FROM%:*}; bs=${BRANCH_FROM##*:}
  B=s3://obsidian-egress-prod-us-east-1/dataprep-output/louislzh/aime/train/$bj
  aws s3 ls "$B/ckpt_step$bs/" >/dev/null 2>&1 || { echo "BRANCH_FROM: $B/ckpt_step$bs not found" >&2; exit 1; }
  SRC=$B; last=$bs; BRANCH_STEP=$bs
  echo "branching from $bj step $bs under run tag ${RUN_TAG:-$JOB_NAME}"
fi
echo "${RUN_TAG:-$JOB_NAME}" | aws s3 cp - "$OUT/RUN_TAG" --only-show-errors
# ---- run lock: the same run may be queued in several queues (user 11/11: "提交多个 queue 都行"). The first job to get a node
# trains and heartbeats; later ones stand by on their node and take over when the holder's heartbeat goes stale (preempted).
REG=s3://obsidian-egress-prod-us-east-1/dataprep-output/louislzh/aime/runs/${RUN_TAG:-$JOB_NAME}
STALE=${LOCK_STALE:-300}
echo "$(date -u +%FT%TZ)" | aws s3 cp - "$REG/jobs/$JOB_NAME" --only-show-errors
standby_since=$(date -u +%s)
while :; do
  if aws s3 ls "$REG/DONE" >/dev/null 2>&1; then echo "run ${RUN_TAG:-$JOB_NAME} already finished"; exit 0; fi
  holder=$(aws s3 cp "$REG/lock" - 2>/dev/null || true)
  if [ -n "$holder" ] && [ "$holder" != "$JOB_NAME" ]; then
    hb=$(aws s3 cp "$REG/hb/$holder" - 2>/dev/null || echo 0); age=$(( $(date -u +%s) - hb ))
    if [ "$age" -lt "$STALE" ]; then
      [ $(( ($(date -u +%s) - standby_since) % 600 )) -lt 60 ] && echo "standby: $holder holds the run (heartbeat ${age}s ago) $(date -u +%FT%TZ)"
      sleep 60; continue
    fi
    echo "lock holder $holder has no heartbeat for ${age}s: taking over $(date -u +%FT%TZ)"
  fi
  echo "$JOB_NAME" | aws s3 cp - "$REG/lock" --only-show-errors
  sleep $((RANDOM % 10 + 5))
  [ "$(aws s3 cp "$REG/lock" - 2>/dev/null)" = "$JOB_NAME" ] && break
done
echo "holding the run lock $(date -u +%FT%TZ)"
( while :; do date -u +%s | aws s3 cp - "$REG/hb/$JOB_NAME" --only-show-errors 2>/dev/null || true; sleep 60; done ) &
HBPID=$!
trap 'kill $HBPID 2>/dev/null || true' EXIT
# the newest checkpoint may belong to another job of this run (a predecessor in another queue): registry beats the chain
LJ=$(aws s3 cp "$REG/latest.json" - 2>/dev/null || true)
if [ -n "$LJ" ]; then
  lj_job=$(echo "$LJ" | python3 -c 'import sys,json; print(json.load(sys.stdin)["job"])')
  lj_step=$(echo "$LJ" | python3 -c 'import sys,json; print(json.load(sys.stdin)["step"])')
  if [ "$lj_step" -gt "${last:-0}" ]; then
    echo "registry: $lj_job holds ckpt_step$lj_step (chain had ${last:-none})"
    SRC=s3://obsidian-egress-prod-us-east-1/dataprep-output/louislzh/aime/train/$lj_job; last=$lj_step
  fi
fi
for j in $({ aws s3 ls "$REG/jobs/" 2>/dev/null || true; } | awk '{print $4}'); do   # every job of the run saved chunks
  aws s3 sync "s3://obsidian-egress-prod-us-east-1/dataprep-output/louislzh/aime/train/$j/chunks" "$W/train/chunks" --only-show-errors 2>/dev/null || true
done
if [ -n "$last" ] && [ "$last" != 0 ]; then
  aws s3 sync "$SRC/ckpt_step$last" "$W/models/resume" --only-show-errors
  RESUME+=(--resume-from "$W/models/resume" --start-step "$last")
  # keep the rows up to the resume step (portable: no gawk match(s, re, arr); on 11/7 that form silently produced an empty
  # file on the pod and the first 300 steps of answer-s0b's metrics were lost). The old train.log is kept as train.log.<step>.
  printf '%s\n' 'import json, sys' 'n = int(sys.argv[1])' 'for line in sys.stdin:' '    try:' \
    '        if json.loads(line).get("step", 0) > n: break' '    except ValueError:' '        continue' \
    '    sys.stdout.write(line)' > "$W/keep_rows.py"
  aws s3 cp "$SRC/metrics.jsonl" - 2>/dev/null | /tmp/vllm_env/bin/python "$W/keep_rows.py" "$last" > "$W/train/metrics.jsonl" || true
  echo "kept $(wc -l < "$W/train/metrics.jsonl") metric rows up to step $last"
  aws s3 cp "$SRC/train.log" "$OUT/train.log.$last" --only-show-errors 2>/dev/null || true
  if [ -n "$BRANCH_STEP" ]; then   # only the branch point's eval (the branch's later evals are its own)
    aws s3 sync "$SRC/eval32/step$BRANCH_STEP" "$W/train/eval32/step$BRANCH_STEP" --only-show-errors 2>/dev/null || true
  else
    aws s3 sync "$SRC/eval32" "$W/train/eval32" --only-show-errors 2>/dev/null || true   # so a missing eval is detected
  fi
  echo "resuming from step $last of $SRC"
fi
echo "inputs ready $(date -u +%FT%TZ)"; nvidia-smi -L || true
PY=/tmp/vllm_env/bin/python
export NCCL_DEBUG=WARN
# NCCL communicator buffers: with the default channel count on an NVSwitch node one communicator took ~8 GiB per GPU
# (a100-smoke2, 12/2), which does not fit beside vLLM on 40 GB A100s. 8 channels x 2 MiB buffers is ample for one node.
export NCCL_MAX_NCHANNELS=${NCCL_MAX_NCHANNELS:-8} NCCL_BUFFSIZE=${NCCL_BUFFSIZE:-2097152}
set +e
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=8 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 \
  $PY -m torch.distributed.run --standalone --nproc_per_node "$NG" rl/train_onpolicy.py --model "$W/models/$MODEL" \
    --rule "$RULE" --seed "${SEED:-0}" --out "$W/train" --upload "$OUT" "${RESUME[@]}" ${TRAIN_ARGS:-} 2>&1 | tee "$W/train/train.log"
rc=${PIPESTATUS[0]}
set -e
aws s3 cp "$W/train/train.log" "$OUT/train.log" --only-show-errors || true
[ -f "$W/train/metrics.jsonl" ] && aws s3 cp "$W/train/metrics.jsonl" "$OUT/metrics.jsonl" --only-show-errors
if [ "$rc" != 0 ]; then echo "training failed (rc $rc)"; kill $HBPID 2>/dev/null || true; aws s3 rm "$REG/hb/$JOB_NAME" --only-show-errors 2>/dev/null || true; exit "$rc"; fi
aws s3 ls "$OUT/TRAIN_DONE" >/dev/null 2>&1 && echo "$(date -u +%FT%TZ)" | aws s3 cp - "$REG/DONE" --only-show-errors
printf '{"code_id": "%s", "code_git": "%s", "model": "%s", "rule": "%s", "seed": %s, "train_args": "%s", "finished": "%s"}\n' \
  "$CODE_ID" "$(sed -n 2p CODE_ID)" "$MODEL" "$RULE" "${SEED:-0}" "${TRAIN_ARGS:-}" "$(date -u +%FT%TZ)" |
  aws s3 cp - "$OUT/DONE.json" --only-show-errors
echo "ONPOLICY_DONE $OUT"
