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
S=${S3_MODELS:-s3://agi-dataprep-us-east-1/louislzh}   # models + wheels; an ap-south-1 mirror (agi-dataprep-ap-south-1) for the B200 queue
S_US=s3://agi-dataprep-us-east-1/louislzh
aws s3 cp "$S/code/aime-$CODE_ID.tar.gz" - | tar -xz -C "$C"
[ "$(head -1 "$C/CODE_ID")" = "$CODE_ID" ] || { echo "code id mismatch" >&2; exit 1; }
cd "$C"
IN=${JUDGE_IN:-$S_US/aime/judge_in}${QUEUE_PREFIX:+/$QUEUE_PREFIX}   # JUDGE_IN: alternative root, e.g. the egress bucket for tasks written by training pods
OUT=s3://obsidian-egress-prod-us-east-1/dataprep-output/louislzh/aime/judge_out/$JOB_NAME
NG=${NGPU:-8}; NS=$((NG / TP)); SHARD=${SHARD:-0}; NSHARDS=${NSHARDS:-1}; IDLE_MIN=${IDLE_MIN:-20}
DP=${DP:-}   # set DP=8 (with TP=1) for data-parallel attention + expert parallelism: one server over all GPUs
[ -z "$DP" ] || NS=1

t0=$(date +%s)
aws s3 sync "$S/lbr/models/$MODEL" "$W/models/$MODEL" --only-show-errors &
if [ ! -x /tmp/vllm_env/bin/python ]; then
  aws s3 sync "$S/lbr/env/vllm-0.30.0/wheels" /tmp/vllm_wheels --only-show-errors
  python -m venv /tmp/vllm_env && /tmp/vllm_env/bin/pip install -q --no-index --find-links /tmp/vllm_wheels vllm==0.30.0
fi
wait
echo "inputs ready $(date -u +%FT%TZ) (+$(( $(date +%s) - t0 ))s)"; nvidia-smi -L || true
PY=/tmp/vllm_env/bin/python

declare -a SPID
for i in $(seq 0 $((NS - 1))); do
  if [ -n "$DP" ]; then GPUS=$(seq -s, 0 $((NG - 1))); PAR="--tensor-parallel-size $TP --data-parallel-size $DP --enable-expert-parallel";
  else GPUS=$(seq -s, $((i * TP)) $((i * TP + TP - 1))); PAR="--tensor-parallel-size $TP"; fi
  CUDA_VISIBLE_DEVICES=$GPUS VLLM_USE_FLASHINFER_SAMPLER=0 HF_HUB_OFFLINE=1 \
    /tmp/vllm_env/bin/vllm serve "$W/models/$MODEL" --served-model-name judge --port $((8100 + i)) \
      $PAR --gpu-memory-utilization "${GPU_UTIL:-0.90}" --max-model-len "${MAXLEN:-49152}" \
      ${VLLM_EXTRA:---trust-remote-code} > "$W/vllm_g$i.log" 2>&1 &
  SPID[$i]=$!
done
for i in $(seq 0 $((NS - 1))); do        # large models load for a long time: wait up to 60 min (or until the server dies)
  for k in $(seq 1 360); do kill -0 "${SPID[$i]}" 2>/dev/null || break; $PY -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:$((8100 + i))/health', timeout=5)" 2>/dev/null && break; sleep 10; done
  $PY -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:$((8100 + i))/health', timeout=5)" || { tail -n 60 "$W/vllm_g$i.log"; exit 1; }
done
echo "vllm servers up $(date -u +%FT%TZ) (+$(( $(date +%s) - t0 ))s)"
find "$W/models/$MODEL" -name "*.safetensors" -delete   # weights are on the GPUs now; /tmp is RAM

URLS=$(for i in $(seq 0 $((NS - 1))); do printf 'http://127.0.0.1:%d ' $((8100 + i)); done)
KW=(); [ -n "${CHAT_KWARGS:-}" ] && KW=(--chat-kwargs "$CHAT_KWARGS")
LIM=(); [ -n "${LIMIT:-}" ] && LIM=(--limit "$LIMIT")
CLAIMS=s3://obsidian-egress-prod-us-east-1/dataprep-output/louislzh/aime/judge_claims/${QUEUE_PREFIX:-$JOB_NAME}
BYTASK=s3://obsidian-egress-prod-us-east-1/dataprep-output/louislzh/aime/judge_bytask
hb() { date -u +%s | aws s3 cp - "$CLAIMS/_hb/$JOB_NAME" --only-show-errors 2>/dev/null || true; }
hb
( while sleep 300; do hb; for f in "$V"/*.verdicts.jsonl; do [ -f "$f" ] || continue; t=$(basename "$f" .verdicts.jsonl); aws s3 cp "$f" "$OUT/$t/verdicts.jsonl" --only-show-errors 2>/dev/null || true; done; [ -f "$V/judge.log" ] && aws s3 cp "$V/judge.log" "$OUT/logs/judge.log" --only-show-errors 2>/dev/null || true; done ) &
UP=$!
trap 'kill $UP 2>/dev/null || true' EXIT

SKIP_CTL=$S_US/aime/judge_ctl/${QUEUE_PREFIX:-none}.skip   # optional control file, writable from devdsk (the egress bucket is not)
list_tasks() {   # names of the task files to consider, in order
  if [ -n "${QUEUE_PREFIX:-}" ]; then
    # $SKIP_CTL: extended regexes, one per line (# comments), of task names the workers of this queue leave alone, read
    # every round. Used to pause the judging of a paused run without restarting workers (12/8: one 1,200-judgement
    # Block chunk of a paused run would otherwise be taken by every N02 worker's own-shard pass).
    local skip; skip=$({ aws s3 cp "$SKIP_CTL" - 2>/dev/null || true; } | { grep -Ev '^[[:space:]]*(#|$)' || true; } | paste -sd'|' -)
    { aws s3 ls "$IN/" 2>/dev/null || true; } | awk '{print $4}' | { grep '\.jsonl\.gz$' || true; } | sed 's/\.jsonl\.gz$//' | sort |
      { if [ -n "$skip" ]; then grep -Ev -- "$skip" || true; else cat; fi; }
  else
    for t in $TASKS; do echo "$t"; done
  fi
}

# Work units are (task file, shard). In queue mode a worker claims units through markers under $CLAIMS so that shards
# of workers that never got a node are taken over by the running ones: own shard index first, then any unclaimed
# shard; up to $TAKE units per round, all judged in one request pool. A unit is finished when its .done marker exists.
if [ -n "${QUEUE_PREFIX:-}" ]; then TAKE=${TAKE:-2}; else TAKE=100000; fi
STALE=${STALE:-900}
alive() {   # alive <job>: its heartbeat is younger than $STALE seconds (stopped / failed workers stop beating)
  local t; t=$(aws s3 cp "$CLAIMS/_hb/$1" - 2>/dev/null || echo 0)
  [ $(( $(date -u +%s) - t )) -lt $STALE ]
}
n_alive() {   # workers of this queue with a fresh heartbeat (at least 1: ourselves)
  local n=0 j t now; now=$(date -u +%s)
  for j in $({ aws s3 ls "$CLAIMS/_hb/" 2>/dev/null || true; } | awk '{print $4}'); do
    t=$(aws s3 cp "$CLAIMS/_hb/$j" - 2>/dev/null || echo 0); [ $((now - t)) -lt $STALE ] && n=$((n + 1))
  done
  echo $(( n > 0 ? n : 1 ))
}
claim() {   # claim <task> <shard>: true if this worker owns the unit (fresh claim, own earlier claim, or a dead owner's)
  local m="$CLAIMS/$1/$2" owner
  owner=$(aws s3 cp "$m" - 2>/dev/null || true); [ "$owner" = free ] && owner=""
  [ "$owner" = "$JOB_NAME" ] && return 0
  if [ -n "$owner" ]; then alive "$owner" && return 1; echo "taking over $1/$2 from $owner (no heartbeat)"; PREV_OWNERS[$1]="${PREV_OWNERS[$1]:-} $owner"; fi
  echo "$JOB_NAME" | aws s3 cp - "$m" --only-show-errors
  sleep $((RANDOM % 4 + 2))
  [ "$(aws s3 cp "$m" - 2>/dev/null)" = "$JOB_NAME" ]
}
declare -A FINISHED
declare -A PREV_OWNERS      # task -> dead workers whose units we took over (their 5-min verdict uploads are reused)
idle=0; n_done=0
while :; do
  units=(); declare -A TAKEN=()      # "task shard"
  mapfile -t all_tasks < <(list_tasks)
  # files with local partial verdicts first (resume what this worker was doing before a restart / in-place switch)
  mapfile -t all_tasks < <({ for t in "${all_tasks[@]}"; do [ -f "$V/$t.verdicts.jsonl" ] && echo "$t"; done; for t in "${all_tasks[@]}"; do [ -f "$V/$t.verdicts.jsonl" ] || echo "$t"; done; })
  # balance: this round take at most ceil(unfinished units / alive workers), so 8 workers split 24 units 3 each and
  # 4 workers 6 each, instead of the first worker grabbing $TAKE (11/9 round 2: 155 / 451 / 610 / 554 requests)
  take=$TAKE
  if [ -n "${QUEUE_PREFIX:-}" ]; then
    # one listing of all .done markers instead of one `aws s3 ls` per (task, shard): task files stay in the prefix after
    # they are judged, and with 370 files x 8 shards the per-unit scan (~0.7 s each) took 35+ min after every restart or
    # preemption before the first claim (12/8). If the listing fails the per-unit checks below still decide correctly.
    while read -r k; do FINISHED[$k]=1; done < <({ aws s3 ls --recursive "$CLAIMS/" 2>/dev/null || true; } | awk '{print $4}' | sed -n "s#^.*/judge_claims/${QUEUE_PREFIX}/\(.*\)\.done\$#\1#p")
    unfinished=0
    for t in "${all_tasks[@]}"; do for sh in $(seq 0 $((NSHARDS - 1))); do
      [ -n "${FINISHED[$t/$sh]:-}" ] || unfinished=$((unfinished + 1))
    done; done
    if [ $unfinished -gt 0 ]; then
      alive=$(n_alive); cap=$(( (unfinished + alive - 1) / alive ))
      [ $cap -lt $take ] && take=$cap; [ $take -lt 1 ] && take=1
      echo "round: $unfinished unfinished units, $alive alive workers -> taking up to $take"
    fi
  fi
  for pass in own any; do
    if [ $pass = any ] && [ -n "${QUEUE_PREFIX:-}" ]; then
      # give the other alive workers (polling every 60 s) time to claim their own shards first; otherwise the first worker
      # that sees a new task grabs up to $TAKE of its shards and the others sit idle (11/9: 4 workers took 660 each)
      delayed=0
      for t in "${all_tasks[@]}"; do for sh in $(seq 0 $((NSHARDS - 1))); do
        [ -n "${FINISHED[$t/$sh]:-}${TAKEN[$t/$sh]:-}" ] && continue
        [ $delayed = 0 ] && { sleep "${ANY_DELAY:-150}"; delayed=1; }; break 2
      done; done
    fi
    for t in "${all_tasks[@]}"; do
      [ ${#units[@]} -ge $take ] && break 2
      if [ $pass = own ]; then shards=("$SHARD"); else shards=($(seq 0 $((NSHARDS - 1)))); fi
      for sh in "${shards[@]}"; do
        [ ${#units[@]} -ge $take ] && break
        [ -n "${FINISHED[$t/$sh]:-}${TAKEN[$t/$sh]:-}" ] && continue
        if aws s3 ls "$CLAIMS/$t/$sh.done" >/dev/null 2>&1; then FINISHED[$t/$sh]=1; continue; fi
        if [ -z "${QUEUE_PREFIX:-}" ]; then units+=("$t $sh"); TAKEN[$t/$sh]=1; continue; fi    # TASKS mode: own shard, no claiming
        claim "$t" "$sh" && { units+=("$t $sh"); TAKEN[$t/$sh]=1; }
      done
    done
    [ -n "${QUEUE_PREFIX:-}" ] || break     # TASKS mode: own shard only
  done
  # release the units this worker still owns from before a restart but did not take this round (the per-round cap), so
  # that idle alive workers can claim them; an owned-but-idle unit otherwise blocks everyone (11/10: jq8b-5 held 7 units
  # and judged them 2 per round while 5 workers waited)
  if [ -n "${QUEUE_PREFIX:-}" ]; then
    for t in "${all_tasks[@]}"; do for sh in $(seq 0 $((NSHARDS - 1))); do
      [ -n "${FINISHED[$t/$sh]:-}${TAKEN[$t/$sh]:-}" ] && continue
      if [ "$(aws s3 cp "$CLAIMS/$t/$sh" - 2>/dev/null)" = "$JOB_NAME" ]; then
        echo free | aws s3 cp - "$CLAIMS/$t/$sh" --only-show-errors && echo "released $t/$sh"
      fi
    done; done
  fi
  if [ ${#units[@]} = 0 ]; then
    [ -n "${QUEUE_PREFIX:-}" ] || break
    [ "$idle" = 0 ] && idle=$(date -u +%s)      # wall-clock idle timer (loop iterations can be slow because of the takeover delay)
    [ $(( $(date -u +%s) - idle )) -ge $((IDLE_MIN * 60)) ] && { echo "no new work for $IDLE_MIN min, exiting $(date -u +%FT%TZ)"; break; }
    sleep 60; continue
  fi
  idle=0
  files=(); shs=(); names=()
  for u in "${units[@]}"; do
    t=${u% *}; sh=${u#* }
    [ -f "$V/$t.jsonl.gz" ] || aws s3 cp "$IN/$t.jsonl.gz" "$V/$t.jsonl.gz" --only-show-errors
    if [ ! -f "$V/$t.verdicts.jsonl" ]; then      # resume: own earlier upload, else a seed (verdicts of stopped workers, devdsk can write there)
      aws s3 cp "$OUT/$t/verdicts.jsonl" "$V/$t.verdicts.jsonl" --only-show-errors 2>/dev/null ||
        aws s3 cp "$S_US/aime/judge_seed/$t.verdicts.jsonl" "$V/$t.verdicts.jsonl" --only-show-errors 2>/dev/null || true
    fi
    for prev in ${PREV_OWNERS[$t]:-}; do         # verdicts the dead previous owner had uploaded before it was preempted
      if aws s3 cp "${OUT%/*}/$prev/$t/verdicts.jsonl" - 2>/dev/null >> "$V/$t.verdicts.jsonl"; then
        echo "reused $(aws s3 cp "${OUT%/*}/$prev/$t/verdicts.jsonl" - 2>/dev/null | wc -l) verdicts of $prev for $t"
      fi
    done
    unset "PREV_OWNERS[$t]"
    files+=("$V/$t.jsonl.gz"); shs+=("$sh"); names+=("$t")
  done
  echo "judging units: ${units[*]} $(date -u +%FT%TZ)"
  # Units of several tasks are judged in one request pool, so a chunk whose own rows are all judged used to wait for the
  # whole pool (11/13: a trainer waited for another run's chunk on the same worker). This watcher marks a unit done
  # (verdicts uploaded first, then the marker) as soon as every key of its shard has a verdict row.
  early_done() {
    local marked=" " t sh
    while sleep 60; do
      for u in "${units[@]}"; do
        t=${u% *}; sh=${u#* }
        case "$marked" in *" $t/$sh "*) continue;; esac
        [ -f "$V/$t.verdicts.jsonl" ] || continue
        $PY - "$V/$t.jsonl.gz" "$V/$t.verdicts.jsonl" "$sh" "$NSHARDS" <<'PYEOF' || continue
import gzip, json, sys
tf, vf, sh, ns = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
with gzip.open(tf, "rt") as f:
    tasks = [json.loads(l) for l in f if l.strip()]
need = {json.dumps(t["key"], sort_keys=True) for t in tasks[sh::ns]}
have = set()
for line in open(vf):
    try:
        r = json.loads(line)
        have.add(json.dumps({k: r[k] for k in sorted(r["_key"])}, sort_keys=True))
    except Exception:
        pass            # a row still being written
sys.exit(0 if need and need <= have else 1)
PYEOF
        aws s3 cp "$V/$t.verdicts.jsonl" "$OUT/$t/verdicts.jsonl" --only-show-errors 2>/dev/null || continue
        aws s3 cp "$V/$t.verdicts.jsonl" "$BYTASK/$t/$JOB_NAME.jsonl" --only-show-errors 2>/dev/null || continue
        echo "$JOB_NAME $(date -u +%FT%TZ) early" | aws s3 cp - "$CLAIMS/$t/$sh.done" --only-show-errors 2>/dev/null || continue
        marked="$marked$t/$sh "
        echo "UNIT_DONE_EARLY $t shard $sh $(date -u +%FT%TZ)" | tee -a "$V/judge.log"
      done
    done
  }
  early_done & ED=$!
  set +e
  $PY rl/judge_vllm.py --tasks "${files[@]}" --shards "${shs[@]}" --out-dir "$V" --urls $URLS "${KW[@]}" "${LIM[@]}" \
    --num-shards "$NSHARDS" --retry-failed \
    --concurrency "${CONC:-64}" --max-tokens "${MAXTOK:-32768}" --temperature "${TEMP:-1.0}" 2>&1 | tee -a "$V/judge.log"
  rc=${PIPESTATUS[0]}
  kill $ED 2>/dev/null; wait $ED 2>/dev/null
  set -e
  for t in $(printf '%s\n' "${names[@]}" | sort -u); do
    aws s3 cp "$V/$t.verdicts.jsonl" "$OUT/$t/verdicts.jsonl" --only-show-errors
  done
  aws s3 cp "$V/judge.log" "$OUT/logs/judge.log" --only-show-errors || true
  [ "$rc" = 0 ] || { echo "judge client failed (rc $rc)"; exit "$rc"; }
  for t in $(printf '%s\n' "${names[@]}" | sort -u); do     # verdicts by task, findable without knowing worker names
    aws s3 cp "$V/$t.verdicts.jsonl" "$BYTASK/$t/$JOB_NAME.jsonl" --only-show-errors
  done
  for u in "${units[@]}"; do
    t=${u% *}; sh=${u#* }
    echo "$JOB_NAME $(date -u +%FT%TZ)" | aws s3 cp - "$CLAIMS/$t/$sh.done" --only-show-errors
    FINISHED[$t/$sh]=1; n_done=$((n_done + 1))
    echo "UNIT_DONE $t shard $sh $(date -u +%FT%TZ)"
  done
done
for i in $(seq 0 $((NS - 1))); do aws s3 cp "$W/vllm_g$i.log" "$OUT/logs/vllm_g$i.log" --only-show-errors || true; done
printf '{"code_id": "%s", "code_git": "%s", "model": "%s", "tp": %s, "tasks": "%s", "queue_prefix": "%s", "units_done": %s, "shard": %s, "nshards": %s, "chat_kwargs": %s, "max_tokens": %s, "temperature": %s, "finished": "%s"}\n' \
  "$CODE_ID" "$(sed -n 2p CODE_ID)" "$MODEL" "$TP" "${TASKS:-}" "${QUEUE_PREFIX:-}" "$n_done" "$SHARD" "$NSHARDS" "${CHAT_KWARGS:-null}" "${MAXTOK:-32768}" "${TEMP:-1.0}" "$(date -u +%FT%TZ)" |
  aws s3 cp - "$OUT/DONE.json" --only-show-errors
echo "JUDGE_DONE $OUT"
