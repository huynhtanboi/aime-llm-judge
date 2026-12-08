# ZMA cloud experiments

Cloud execution and reporting handoff: [2026-12-06 cloud agent guide](2026-12-06_cloud_agent_guide.md).

Two separate experiments run on the repository's existing Kraken + S3 infrastructure:

| Experiment | Wrong-answer reward | Correct-answer reward |
|---|---|---|
| [exp01_direction_progress](exp01_direction_progress/) | beta * level / 4 when the route is viable; invalid route = 0 | 1 by default; optional direction_gate rejects invalid routes |
| [exp02_step_position](exp02_step_position/) | beta * (first error boundary - 1) / total Kimi-segmented semantic steps | 1 |

Direction progress uses levels 0–4. Step position supports first-ever or first-unrepaired
error (default unrepaired). Truncated/no-answer outputs score 0. Unknown judgments
mask the entire training group. Neither reward is a calibrated completion percentage.

## Correction experiment

[exp03_judge_correction](exp03_judge_correction/) trains second-turn revisions with
Kimi feedback and binary outcome reward, compared with generic feedback. It now has a two-turn
implementation and its own [run instructions](exp03_judge_correction/README.md), with
GPU/cloud smoke still pending. The commands below apply to exp01/exp02, not exp03.

## Experiment numbering

Use `expNN_short_name` for experiment folders. The next experiment is `exp04_<short_name>`;
keep existing numbers stable and do not reuse them. Each folder owns its judge, config,
submission entry point, and README with a run log. Shared cloud code stays in this directory.

Use run names such as `zma-exp01-s0` and `zma-exp02-s0`; add a suffix for each new run.
Seed, beta, and baseline variants belong to the same experiment and can be recorded in
its run log. The `experiment` field in config.json remains the reward method identifier
(`direction_progress` or `step_position`), independent of the folder number.
Adding a new reward method also requires registering it in runtime.py and cloud_tasks.py.

## What is configured

- Solver: Qwen3.5-9B, non-thinking, inherited from the existing rollout/training code.
- Judge: self-hosted **Kimi-K2.6 thinking**, one node per worker as TP=1 x DP=8 with expert parallelism (`kimi26dp`; TP=8 replicates the MLA KV cache and runs ~4x slower).
- Judge parameters: thinking=true, temperature=1, top_p=1, max_tokens=32768,
  timeout=3600 seconds, seed=0, two resamples after truncation.
- Four judge shards / four workers per experiment by default. Workers claim tasks dynamically.
- Training queue: `o2-ermis-p5e-sonic-int-tas` (eight H200 GPUs; user 12/8 PST: all experiments go to this queue). Trainers there get the H200 memory flags (`--vllm-sleep --gpu-mem 0.45`, no CPU offload); `rl/zma/cloud.py` picks the A100 flags only for queues with `p4` in the name.
- Judge queue: `o2-ermis-p5e-sonic-int-tas` (one whole 8 x H200 node per Kimi worker).
- Train/dev: frozen train_v1 (716) and dev_v1 (96), dev sampling 8 answers per problem.
- Training: 16 answers per problem, 8 problems per fresh chunk, one update per chunk,
  144 updates, max 16384 tokens, lr=1e-6, KL=0.01, fixed loss denominator,
  centered advantages without std division, weight decay=0, whole-group unknown mask.
- beta=0.5, seed=0 initially. Change copies of config.json for subsequent conditions.

Sampling count matches historical judged experiments; the fresh schedule and optimizer
settings follow the newer protocol, not the old 96-problem/12-update Partial-credit run.
Always run a matched baseline rather than compare directly with historical tables.

## Cloud architecture

```text
Kraken training pod: sample current policy
    -> S3 judge_in/<run>/<chunk>.jsonl.gz
Kraken Kimi workers: evaluate the new method-specific prompt
    -> S3 judge_bytask/<chunk>/ + shard completion markers
Training pod: verify task hash, map judgment to reward, update GRPO, evaluate/checkpoint
```

No public API key, LiteLLM installation or cross-node HTTP endpoint is required for
this default path. Worker-to-vLLM calls use localhost and Python's standard library.
Old taxonomy tasks still use their original prompt. ZMA tasks carry a method/version
and content hash; they are never interpreted as C0/SC labels.

The submission tools reuse `rl/kraken/submit_judge.sh` and `submit_onpolicy.sh`, including
immutable code packaging, model download, GPU environment setup and S3 output storage.
Use a dev machine with the same AWS/Kraken authorization as previous experiments.
Existing resource names and S3 paths are inherited, not independently provisioned here.

## 1 Preview a short cloud smoke run

From the repository root:

```bash
python3 rl/zma/exp01_direction_progress/submit.py --name zma-dir-smoke --smoke
python3 rl/zma/exp02_step_position/submit.py --name zma-step-smoke --smoke
```

These commands only print the job plan. `--smoke` runs four updates, saves every
update, then evaluates four dev problems at step 4. It retains 16 samples per train
problem and the same reward settings. It is a pipeline test, not evidence of improvement.

## 2 Submit on the configured cloud dev machine

```bash
python3 rl/zma/exp01_direction_progress/submit.py --name zma-dir-smoke --smoke --submit
python3 rl/zma/exp02_step_position/submit.py --name zma-step-smoke --smoke --submit
```

Each proposed-method submission creates four Kimi worker jobs plus one training job.
Choose available queues / worker counts in the experiment config before submitting.
The launcher freezes the resolved config into `rl/zma/run_configs/<name>.json` before
packaging code. Submission logs are saved in `rl/zma/runs/<name>/`.
Job names must be unique. Use `--config PATH`, `--seed N`, `--steps N` as needed.

## 3 Matched formal comparison after the smoke succeeds

```bash
# Outcome-only baseline: one training job, no judge workers.
python3 rl/zma/exp01_direction_progress/submit.py --name zma-outcome-s0 --baseline --seed 0 --submit
# New rewards: workers plus training.
python3 rl/zma/exp01_direction_progress/submit.py --name zma-direction-s0 --seed 0 --submit
python3 rl/zma/exp02_step_position/submit.py --name zma-position-s0 --seed 0 --submit
```

Repeat with seeds 1 and 2 after the pilot. The shared baseline can serve both methods
when model, seed and training protocol match. Next compare beta=0.5 versus 0.2 using
copied configs. Direction gating and `shuffle=true` are separate controlled follow-ups.
Shuffle permutes known wrong-answer rewards only, preserving their within-problem
multiset. Report how many groups have distinct, actually shuffleable rewards.

## Monitoring, recovery, and outputs

```bash
kraken -p obsidian jobs describe -j zma-dir-smoke
```

Existing pod logic restores saved rollout chunks and checkpoints after preemption.
New task hashes reject labels from mismatched rollouts/prompts. A preemption between
chunk save and task upload is handled by re-uploading the missing task.
Judge failures become unknown, never a fabricated zero reward. Queue failures are
broadcast to all training ranks. Resume uses the repository's existing optimizer-state
behavior; it is not guaranteed to reproduce an uninterrupted run exactly.

Training waits for judge shards (`judge_wait_exit=0`); no extra resubmission daemon is
required. Slow judge queues may still trigger platform idle policies or the configured
4-hour no-progress timeout. Workers exit after 60 idle minutes. If workers expire while
training waits, submit replacement workers on the SAME run queue, with a new name suffix:

```bash
python3 rl/zma/exp01_direction_progress/submit.py --name zma-dir-smoke --smoke \
  --kind workers --worker-tag retry1 --submit
```

Use exactly the original config/seed/smoke options when replacing workers. `--kind train`
submits only a trainer if workers already exist. Earlier successful jobs remain active if
a later submission fails; inspect the recorded submission logs before retrying.

Training output: `s3://obsidian-egress-prod-us-east-1/dataprep-output/louislzh/aime/train/<name>/`.
This includes metrics, eval32, checkpoints, rollout snapshots and `zma/` experiment metadata
and judgment logs. New rewards/verdicts are saved in snapshots. Raw worker judgments and
token usage are stored in the normal judge_out/judge_bytask locations. All-wrong groups
are eligible for judging and can acquire nonzero policy gradients.

Compare answer accuracy and independently judged joint correctness; also inspect length,
truncation, masked groups, active groups, judge failures and confidence intervals. Use the
same checkpoint-selection rule and do not tune on confirm_test. Baseline and proposed runs
may have different mask rates; report this confound. On a common buffer, use matched masks.

## CPU checks

```bash
python3 -B -m unittest discover -s rl/zma/tests -v
```

Fixtures under `tests/fixtures/` are hand-written. Tests cover queue task format, mocked worker decoding,
Kimi thinking request parameters, reward mapping, masking, version mismatch and launch
plans. They do not establish GPU compatibility or mathematical judge accuracy. No real
cloud job has been launched by this implementation session; improvement is not measured.

## Run log (louislzh)

| Date (UTC) | Run | What | Notes |
|---|---|---|---|
| 2026-12-06 22:3x | `zma-20261206-e03-kimi-smoke`, `-e01-smoke`, `-e02-smoke` (+ one `-judge-0` worker each) | smoke runs, 4 updates, 4 dev problems, 1 Kimi worker / 1 shard (`config_smoke.json`) | fixes before launch: judge queue `o2-sonic-p5en-iad210` had no allocation -> `o2-ermis-p5e-sonic-tas`; `kimi26` (TP=8) -> `kimi26dp`; `MAXLEN=65536`. Both queues over-subscribed at submission (A100 -23, H200 -1; N02's six Kimi workers queued ahead) |
| 2026-12-06 23:1x | `zma-20261206-e03-base-eval` (`--steps 0`), `zma-20261206-e03-generic-s0`, `zma-20261206-e03-kimi-s0`, `zma-20261206-base-s0` (`--baseline`), `zma-20261206-e01-s0`, `zma-20261206-e02-s0` | formal seed-0 matrix, `config_run.json` (2 Kimi workers / 4 shards per judged run) | submitted before the smokes had run (user: 先提交), so they queue behind them; if a smoke fails the matching formal run is stopped before it starts. Seeds 1/2 after seed 0 is healthy |
| 2026-12-07 00:4x | all 12/6 judged runs stopped; `zma-20261207-{e03-kimi,e01,e02}-smoke` resubmitted | **parser bug**: Kimi leaves LaTeX backslashes unescaped inside JSON strings; 26/27 exp01 verdicts and 26–31/96 exp03 feedback items were `unparseable`, so 60–100% of groups were masked. Fixed in `rl/zma/text.py` (`repair_json_escapes` before decoding, solver text as oracle for `\n \t \f \b \r`), whitespace-insensitive quote/coverage checks, raw text kept for failed verdicts. `zma-20261206-base-s0` (outcome baseline, no judge) keeps running. Formal seed-0 runs are relaunched after these smokes show parseable verdicts |
| 2026-12-07 02:4x | second parser round after inspecting raw Kimi output (`raw_feedback` is now stored for every failed verdict) | the 12/7 e01 smoke still had 22/22 failures; replaying them locally: 15 were **paraphrased / abbreviated quotes** (`$W > L$` quoted as `W > L`, `6!/(1!1!4!)` for `\frac{...}`, "..." ellipses) rejected by the exact-quote rule, 7 were **malformed JSON** (`"evidence": "a" and "b"`, `"a", "b"`, no final object). Amendments: evidence quotes are verified loosely (whitespace, `$`, braces, backslashes ignored; ellipsis pieces in order) and **recorded as `evidence_verified` instead of rejecting the verdict** (exp01, exp02 step evidence, exp03 issues); exp02 coverage = in-order match on math-canonical text with `coverage >= 0.8` (recorded); glued quote strings repaired; worker **re-samples up to 2x on a parse failure** (`parse_retries`, logged). Replay of the 22 failed verdicts: 16/22 decode without resampling (was 0). Tests: 27 pass. Smokes relaunched as `zma-20261207b-*` |
| 2026-12-07 17:5x | `zma-20261207b-*` smoke results | **e01**: passed (4 updates, step-4 eval, TRAIN_DONE); 0 parse failures over 82 verdicts (1 resample), 1 of 8 groups masked per round, evidence quotes verified 45% (recorded, not enforced); level distribution invalid/1 (33%), viable/1 (25%), viable/2–4 (25%), invalid/4 conflicts → unknown (5%). **e02**: ran, but 60–75% of judgements **truncated at the 32k output cap** (Kimi must copy the whole solution into `text` fields plus reason) → 4 of 8 groups masked per round; the decoded ones have coverage 1.00 and ~7 semantic steps. Fix: `judge_api.max_tokens` 65536, worker `MAXLEN` = max_tokens + 32k. **e03**: step-0 evaluation of both feedback conditions worked (4 contexts, all initially correct, no right→wrong), step 1 trained (peak 20.6 GiB), then **OOM in the FLA linear-attention backward** on a 25k-token correction context (initial 16k + feedback + revision) on the 40 GB A100; generation also took 2 h per round there. Fix: exp03 trainers move to the H200 queue (141 GB, no CPU offload); exp01/02 stay on A100. Both deviations are config changes, no reward/protocol change. `base-s0` (outcome baseline, A100) at step 57 |
| 2026-12-07 21:0x | `zma-20261207c-e03-kimi-smoke` on H200: **passed** (4 updates, step-0 and step-4 evals of both feedback conditions, TRAIN_DONE). `zma-20261207c-e02-smoke` (64k judge budget) running on A100. Formal seed 0 submitted: `zma-20261207-e01-s0` (A100, running), `zma-20261207-e02-s0` (A100, pending), `zma-20261207-e03-base-eval` / `-e03-generic-s0` / `-e03-kimi-s0` (H200 trainers, queued) | all 10 formal Kimi workers are queued on H200 (0 free, ~100 GPUs ahead); B200 also full. The e01 trainer therefore waits at round 1 for its workers. exp03 cannot go to A100: an 8k cap would truncate 34% of solutions (12k: 9%), and the OOM is at 25k-token contexts, so the 16k+16k design needs the 141 GB nodes. Devdsk watchdog (`rl/kraken/judge_watchdog.py`, rl branch) resubmits idle-exited workers and now also auto-resumes platform-stopped trainers |
| 2026-12-08 10:4x | priority | user instruction: all submissions at **LOW** priority from now on. Defaults changed in `rl/kraken/submit_*.sh` and `rl/zma/cloud.py`; jobs already running keep NORMAL. LOW jobs are preempted by any NORMAL job on the queue, so expect more restarts; trainers resume from checkpoints / saved chunks and the devdsk watchdog resubmits workers |
| 2026-12-08 11:0x | queues | user instruction: submit to the **nodepool queues** from now on — trainers of exp01/02 and the outcome baseline on `obsidian-2-p4d.24xlarge-us-east-1-tas` (A100), exp03 trainers and all Kimi workers on `obsidian-2-p5e.48xlarge-us-east-1-tas` (H200), both at LOW priority. These are the SYSTEM queues of each nodepool (quota 4 / 3 nodes, queue priority 0, open access): jobs there run on idle capacity and are the first to be preempted. Jobs already running in the Sonic queues are left where they are |
| 2026-12-08 11:3x | footprint and priority | user instructions: do not hold many nodes at once; non-urgent jobs LOW, urgent jobs NORMAL. Trimmed: **exp02 paused** (`zma-20261207-e02-s0`, the `c` smoke and their three Kimi workers stopped — the formal run had not completed a round, and at the 64k budget 20–30% of judgements still fail, so ~45% of groups are masked; resume after the judging design is changed), **one Kimi worker per zma run** instead of two (`-judge-1` of e01 and the three exp03 runs stopped; a round now takes up to two worker passes). Classification used from here on: N02 (and its `qn` workers) urgent = NORMAL; all zma runs, N03, N05 non-urgent = LOW. Running jobs keep the priority they were submitted with |
| 2026-12-08 11:1x (clock-checked; the three rows above were logged ~40 min early) | judge workers | two worker inefficiencies found while checking why judging lagged after a preemption wave (10:20 UTC): (1) a worker checked every (task, shard) `.done` marker with its own `aws s3 ls` — 370 task files x 8 shards on the `qn` queue = 35+ min after every start before the first claim; now one recursive listing per round (4 s). (2) `TAKE=2` made a single worker judge a 4-shard task in two request pools and fed the Kimi server ~10–27 concurrent requests where the `kimi26dp` profile is sized for 160; `rl/zma/cloud.py` now passes `TAKE = ceil(judge_shards / judge_workers)`. `config_run.json` of exp01/02/03 set to **`judge_workers: 1`** (the footprint rule above; one worker takes the whole task in one pool). Also new: `judge_ctl/<prefix>.skip` in `agi-dataprep` (regexes of task names a queue's workers leave alone, re-read every round) to pause judging of a paused run from devdsk. Workers already running keep the old code and `TAKE=2` until they are replaced |
| 2026-12-08 11:35 | `zma-20261207-e03-base-eval` **done** (`--steps 0`, base Qwen3.5-9B, dev 96 problems, 1 first attempt + 8 revisions each) | first attempt correct on 81/96 (0.844). Revision accuracy: **generic feedback 0.900, Kimi feedback 0.943**; of the 15 problems first answered wrong, revisions are correct in 0.375 (generic) vs **0.633** (Kimi) of attempts; correct first attempts turned wrong in 0.003 vs 0.000. Kimi marked `issues_found` on all 15 wrong first attempts and on 20 of the 81 correct ones. Leak check: the ground-truth answer appears as a number in 1 of the 15 feedback texts (2004-I-15, where 0/8 revisions were fixed). Only 15 wrong first attempts, so this is the size of the gap the trained arms are compared against, not a result on its own. The eval took 71 min, almost all of it waiting for the Kimi worker. Its judge worker was stopped after the run finished |
| 2026-12-08 11:4x | replacement of the N02 (`qn`) judge workers by `TAKE=8` workers | four replacements submitted to the H200 nodepool queue got nodes within 3 min and were preempted 9–17 min later, before Kimi had loaded (15–25 min). One is left queued as a probe, three were stopped; the four older workers (Sonic H200 queue, `TAKE=2`) keep serving. Same risk for the zma workers once they are resubmitted to the nodepool queue: a Kimi worker needs a node for more than 25 min before it judges anything |
| 2026-12-08 19:1x | queues, outcome baseline | user instruction: **all experiments go to `o2-ermis-p5e-sonic-int-tas`** from now on (H200, Sonic, queue priority 10, quota 0 at the time, so jobs borrow idle Sonic nodes; a 1-GPU probe was admitted in 23 s and could read agi-dataprep and write the egress bucket). `config_*.json` training and judge queues switched. `zma-20261206-base-s0` was in a crash loop on A100: vLLM ran out of memory in the GDN prefill after the step-136 weight sync (the FSDP process kept 5.7 GB on each 40 GB GPU), three restarts of ~2 h each from ckpt 120; stopped and resumed as `zma-20261206-base-s0-r1` on the new queue (`RESUME_JOB`, H200 flags, same training arguments otherwise) |
| 2026-12-08 21:4x | `zma-20261207-e03-generic-s0` stopped | user paused new work to rethink cost (12/8 11:20 AM PST); this arm's Kimi worker had been cancelled while queued, and the trainer had sat idle since 12:59 UTC waiting for its step-24 eval judgements (the eval task was never claimed). Stopped to free the H200 node; `ckpt_step24` exists, so it resumes from step 24 (`RESUME_JOB`) together with a Kimi worker for its evals. The outcome baseline `-r1` (resume from ckpt 120) was also cancelled before it started |
| 2026-12-08 22:0x | user decision: keep only `zma-20261207-e03-kimi-s0` + `-judge-0` | everything else stopped to cut cost: `zma-20261207-e01-s0` (round 26/144) and its worker, the exp03 generic arm (ckpt_step24), all PLAN_N N02 jobs. exp01 and the generic arm resume from their latest checkpoints if restarted; exp01's matched outcome baseline `zma-20261206-base-s0` has ckpt_step120 |
| 2026-12-08 22:4x | **all zma runs stopped** (user decision) | `zma-20261207-e03-kimi-s0` stopped at round 31/144 (ckpt_step24) with its worker. Why (details in `rl/EXPERIMENT.md` §0.8): over 30 rounds only 1.03 of 8 groups per round carried a policy-gradient signal (contexts whose first attempt is already correct give all-correct revision groups), so 7 of 8 Kimi feedback calls per round did not contribute; and the 96-context eval has about ±0.02 run-to-run noise for the same untrained model (Kimi-feedback revision accuracy 0.911 / 0.944 / 0.943 in three step-0 evals), so the round-24 value 0.930 is not distinguishable. The no-training effect of Kimi feedback is consistent across the three step-0 evals (+0.03 to +0.05 over generic feedback). Proposed redesign before any further exp03 training: one large no-training eval on ~500 wrong first attempts with three feedback types (generic / verdict-only / Kimi), then training on wrong first attempts only with feedback generated offline |
