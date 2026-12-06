# Cloud agent guide: ZMA reward experiments

Date: 2026-12-06 (America/Los_Angeles)

Status at handoff: local fixture tests and launch previews passed; cloud training and measured results are pending.

## Objective and scope

Run the two experiments below, compare them with a matched outcome-only baseline,
analyze the evidence, and produce a dated Markdown report. Work from the repository
root. Keep experiment-specific changes and outputs under `rl/zma/`; preserve existing
research records. Read `rl/zma/README.md`, both experiment READMEs, and applicable
`AGENTS.md` instructions before executing. This document is the execution plan;
successful submission alone does not complete the task.

| Arm | Folder | Reward for a finished wrong answer | Reward for a correct answer |
|---|---|---|---|
| Shared outcome baseline | Use exp01 launcher with `--baseline` | 0 | 1 |
| exp01 | `rl/zma/exp01_direction_progress/` | Invalid direction: 0; viable direction: `0.5 * level / 4` | 1 |
| exp02 | `rl/zma/exp02_step_position/` | `0.5 * (k - 1) / T` | 1 |

For exp01, use `mode=outcome_progress`, levels 0–4, and `shuffle=false`.
For exp02, use `boundary=unrepaired`: k is the earliest error without an explicit
verified repair; T is the number of semantic steps segmented by Kimi in the same call as judging.
The final ANSWER line belongs to the final step. Python validates exact ordered coverage
of the raw solution; missing solver numbering is not an error. Use prompt version
`step-position-v2-semantic`, matching workers, and fresh run names; do not reuse v1 labels.
Truncated/no-answer responses receive 0. Required unknown/failed judgments mask the
whole training group; never convert those failures into a zero label. Neither reward
is a calibrated percentage of mathematical completion. Both update whole trajectories.

The strict direction gate (invalid direction gives 0 even when the answer is correct)
is an optional later ablation, not the default exp01 arm. Do not mix its results into
the primary comparison.

## Fixed protocol

- Solver: Qwen3.5-9B, using the existing non-thinking rollout pipeline.
- Training judge: Kimi-K2.6 with thinking enabled, using the existing S3/worker pipeline.
- Train/dev: `rl/data/splits/train_v1.jsonl` and `dev_v1.jsonl`; verify counts and hashes.
- Per problem: 16 training answers; 8 dev answers. Keep prompts and decoding settings
  identical across all arms, including the step-format instruction.
- 144 updates, 8 problems per chunk, 1 update per chunk, 8 problems per step.
- LR 1e-6, KL 0.01, max output 16384 tokens, no advantage standard-deviation division,
  fixed loss denominator and minibatch mode, weight decay 0, unknown policy mask-group.
- Evaluate and checkpoint every 24 steps; primary endpoint is step 144 dev accuracy.
  Intermediate curves are secondary; do not select a different best checkpoint per arm.
- Run seeds 0, 1, 2 for each arm: nine formal training runs, with one shared baseline
  per seed. Start with seed 0 for all three arms before extending to seeds 1 and 2.

The frozen configs are the executable source of truth. Record any discrepancy with
this guide before training; do not silently change a reward or comparison protocol.
Historical Partial-credit runs are context, not a matched control. Do not tune on
`confirm_test`; this plan's primary evaluation is dev, not a held-out confirmation claim.

## Preflight and smoke tests

1. Record the git revision, working-tree diff, config and prompt versions/hashes, dataset
   hashes, runtime environment, and model identifiers. Include untracked implementation
   files in the reproducibility snapshot; a commit hash alone may not capture this work.
2. Verify AWS/S3 access and Kraken queues using the existing submission scripts. Default
   proposed runs launch four Kimi workers (8 H200 GPUs each) plus an 8-A100 trainer.
   Schedule runs within available resources; do not launch the entire matrix blindly.
3. Run CPU checks and preview each plan:

```bash
python3 -B -m unittest discover -s rl/zma/tests -v
python3 rl/zma/exp01_direction_progress/submit.py --name zma-20261206-e01-smoke --smoke
python3 rl/zma/exp02_step_position/submit.py --name zma-20261206-e02-smoke --smoke
```

4. Submit those same commands with `--submit`. Also smoke-test the baseline:

```bash
python3 rl/zma/exp01_direction_progress/submit.py --name zma-20261206-base-smoke --baseline --smoke --submit
```

Smoke runs have four updates and evaluate only four dev problems. Verify that all four
updates complete, evaluation and checkpoints exist, and parameters/gradients are finite.
For both proposed methods inspect real queued tasks, raw judgments, decoded verdicts,
and computed rewards. Check Kimi thinking settings, task hashes, S3 delivery, group
masking, and semantic-step coverage validation. Confirm that at least some eligible wrong answers
receive informative rewards; if none do, investigate before spending on formal runs.

Manually recompute reward mapping for at least 20 judged samples per method, or all
available samples if fewer. Include unknowns, repaired errors, and high partial credit.
This verifies implementation behavior, not human calibration of mathematical accuracy.
Document failures and fixes; rerun smoke checks after relevant code changes. Do not
interpret smoke accuracy as evidence of improvement.

## Formal execution

After smoke validation, run the following for seed 0, then repeat with seed 1 and 2,
changing both `--seed` and the `s0` name suffix. Preview without `--submit` first.

```bash
python3 rl/zma/exp01_direction_progress/submit.py --name zma-20261206-base-s0 --baseline --seed 0 --submit
python3 rl/zma/exp01_direction_progress/submit.py --name zma-20261206-e01-s0 --seed 0 --submit
python3 rl/zma/exp02_step_position/submit.py --name zma-20261206-e02-s0 --seed 0 --submit
```

Use unique run names. The date above identifies this experiment series; record actual
start/end timestamps separately. For a new series, replace the date consistently.
Do not reuse names for changed configs. Additional variants use copied configs with
`--config PATH`; do not overwrite configs belonging to completed or active runs.

Monitor trainer and worker jobs, progress, throughput, and judgment failures. Example:

```bash
kraken -p obsidian jobs describe -j zma-20261206-e01-s0
```

Submission logs are under `rl/zma/runs/<name>/`; resolved configs are under
`rl/zma/run_configs/<name>.json`. Training artifacts are under:

```text
s3://obsidian-egress-prod-us-east-1/dataprep-output/louislzh/aime/train/<name>/
  metrics.jsonl
  eval32/step<step>/dev/
  ... checkpoints, snapshots, and zma/ judgment records ...
```

The `eval32` directory name does not imply 32 samples: verify eight dev samples per
problem from actual records. Keep raw worker outputs and token usage as well.

Workers expire after 60 idle minutes. If needed, replace only workers on the same run
queue, preserving original seed/config/smoke options:

```bash
python3 rl/zma/exp01_direction_progress/submit.py --name zma-20261206-e01-s0 --seed 0 --kind workers --worker-tag retry1 --submit
```

For exp02 use its launcher. Inspect partial submission logs before retrying to avoid
duplicate trainers. Record preemptions/resumes: optimizer recovery may differ from an
uninterrupted run. Verify step 144 and complete eval artifacts, not just job exit status.
If access or capacity blocks execution, preserve completed work and report the exact
blocker and remaining commands; do not substitute a different judge/model silently.

## Analysis

Create reproducible analysis code under `rl/zma/analysis/` only as needed. Save derived
tables and plots under `rl/zma/reports/2026-12-06/`, with source artifact paths and the
exact analysis command. Deduplicate resumed outputs by run, checkpoint, problem, and
sample index; flag conflicting duplicates. Verify identical problem IDs and sample
counts across arms. Report missing evaluations rather than silently dropping them.

1. **Primary metric:** per-problem fraction of correct answers, averaged over dev
   problems at step 144. Report each seed, mean and sample SD across seeds, and paired
   differences against the same-seed baseline in percentage points. Include exp01 vs
   exp02. Plot dev accuracy versus update for every seed and arm.
2. **Uncertainty:** compute a 95% paired bootstrap over problem IDs, preserving all
   eight samples for each problem. For the aggregate contrast, average paired per-problem
   differences across seeds before bootstrapping problems. State that this interval
   conditions on the three observed seeds; show seed variability separately. Use 10,000
   replicates and bootstrap seed 0. Never treat the eight answers as independent problems.
   `rl/compare_evals.py` provides per-seed paired comparisons from per-problem CSVs;
   inspect its input format and validate complete matching IDs before reuse.
3. **Process quality:** separately evaluate final-checkpoint answer-correct responses
   using a fixed process-correctness rubric, blinded to arm and reward. Joint correctness
   is the fraction of ALL answers that are both answer-correct and process-correct;
   process correctness among correct answers has a different denominator. Judge all
   eight samples where answer-correct, across all arms. Report unknown coverage and
   joint-correctness lower/upper bounds when labels remain unknown.
   Reuse the evaluation pipeline after checking compatibility: `rl/judge_eval.py`
   currently loads older problem files, so it must be adapted/validated against the
   frozen dev split before use. Training partial-credit judgments are not process-eval
   labels. If the evaluator is also Kimi-K2.6, explicitly report shared-model bias;
   a separate prompt is not an independent model. If evaluation is blocked, mark this
   metric pending instead of inferring it from answer accuracy.
4. **Training diagnostics:** report response length, truncation, missing ANSWER,
   failed/unknown judgments, masked-group fraction, effective unmasked updates/groups,
   all-wrong groups, and groups with nonzero reward variance. Plot reward distributions
   for wrong answers. Define denominators and record missing telemetry explicitly.
   Exp01: viable/invalid/unclear rates and level distribution. Exp02: T, k, k/T,
   repairs, segmentation/coverage failures, and wrong-answer/no-error conflicts.
5. **Failure analysis:** inspect at least 20 examples per method, stratified across
   high/low rewards and suspicious cases. Look for verbosity inflation, trivial steps,
   late errors, unsupported transitions, and false repairs. Include problem/sample IDs,
   short excerpts, judge evidence, computed reward, and your assessment. An agent review
   is not human calibration; label it accurately and retain examples for human review.
6. **Cost and confounds:** report elapsed time, GPU-hours if available, judge tokens,
   retries, and failed runs. Compare mask rates and effective training exposure; a gain
   may reflect these differences. On a saved common rollout buffer, compare signals with
   matched masks if useful; label this diagnostic, not a replacement for retraining.

## Deliverables and interpretation

Write `rl/zma/reports/2026-12-06/results.md` in English, with actual execution dates,
and update each experiment README's run log. Include:

- A short verdict for each method: improvement, degradation, inconclusive, or incomplete.
- Protocol and deviations; links to frozen configs, code snapshot, job IDs, and artifacts.
- A per-seed table and aggregate table with the columns below; use `pending` for missing
  results, never invented numbers or zeros.
- Accuracy curves, reward/length diagnostics, representative failure examples, cost,
  limitations, and a specific next experiment justified by the evidence.
- A reproducibility command and a list of incomplete runs or analyses.

| Arm | Seed | Completed step | Dev accuracy | Difference vs baseline (pp), 95% CI | Joint correctness / coverage | Masked groups | Truncation | Mean tokens | Artifact |
|---|---|---|---|---|---|---|---|---|---|---|

Do not claim success from higher training reward alone. If intervals include zero or
seeds disagree, state that evidence is inconclusive. Separate answer improvements from
reasoning-quality improvements. Report negative and failed runs as well as positive ones.

Only after the primary matrix is analyzed, propose controlled follow-ups: beta=0.2,
direction_gate, first-ever error boundary, or shuffled wrong-answer rewards. These are
not automatically part of this execution scope. Preserve experiment numbers; new methods
start at `exp03_<short_name>`, while parameter variants stay with their parent experiment.
