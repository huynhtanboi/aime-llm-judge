# Remote agent handoff: Experiment 03 — Judge Correction

Date: 2026-12-06 (America/Los_Angeles)

## Objective and handoff status

Run the exp03 pipeline on the configured cloud infrastructure, compare Kimi-specific
feedback with a generic-feedback control, preserve all generated records, and produce a
reproducible results report. Read this folder's README and PLAN before running commands.
Follow applicable repository AGENTS.md instructions.

At handoff, implementation and 24 local CPU tests have passed. Cloud jobs, GPU training,
feedback quality and improvements have **not** been verified. Exp03 and this guide are
delivered together on branch `zma`; the older commit `6774056` does not contain them.
Fetch the commit containing this guide and implementation before proceeding.
Do not run old code just because the branch name matches. Record the actual revision.

Keep exp01/exp02 unchanged. Implement fixes needed to make exp03 run, document them, and
repeat relevant checks. Do not silently replace the solver, judge, reward, data splits,
or training protocol. Do not start SFT or delete correction candidates as part of this task.

## 1. Verify the code and environment

On a clean remote checkout, fetch and fast-forward the zma branch. If the checkout has
local changes or diverges, preserve that work and resolve explicitly; never reset it away.

```bash
git fetch origin
git switch zma
git pull --ff-only origin zma
git rev-parse HEAD
git status --short
python3 -B -m unittest discover -s rl/zma/tests -v
python3 rl/zma/exp03_judge_correction/submit.py --help
```

Required files include `feedback.py`, `rollout.py`, `config.json`, `submit.py`, and
`analyze.py` in this folder. The trainer must support `--correction-config`, and the S3
worker must recognize `judge_correction`. An absent file means the handoff is incomplete.

Confirm AWS read/write access to the existing egress prefix and Kraken queue access.
Use the inherited infrastructure; credentials are not stored in this guide. Default
resources per run are four Kimi workers, each with 8 H200 GPUs, plus an 8-A100 trainer.
Schedule within actual available capacity; no need to launch the entire matrix at once.

Default evaluation includes BOTH generic and Kimi feedback. Therefore, the generic
training control also needs Kimi workers for evaluation. Use `--arm generic` for that
control, not `--baseline` (which is deliberately rejected for exp03).

## 2. Freeze the scientific protocol

| Setting | Primary experiment |
|---|---|
| Solver / feedback model | Qwen3.5-9B / Kimi-K2.6 thinking |
| Initial attempts | 1 per problem from the current solver |
| Correction contexts | Same problem + initial response + one fixed feedback item |
| Revisions | 16 per training context; 8 per dev context |
| Reward | Correct final revised answer = 1; otherwise 0; no beta |
| Loss | Revision tokens only; prompt/initial attempt/feedback excluded from target loss |
| Training arms | Generic instruction versus Kimi-specific feedback |
| Training schedule | 144 updates; 8 problems per chunk; 1 update per chunk |
| Optimizer | LR 1e-6, KL 0.01, weight decay 0, fixed denominator/minibatch, centered advantages |
| Output caps | 16384 initial tokens; 16384 revision tokens |
| Solver context | 49152 tokens; validate capacity in smoke, not an assumed GPU guarantee |
| Evaluation | Step 0 and every 24 updates; primary endpoint step 144 |
| Formal seeds | 0, 1, 2 for each arm: six formal runs |
| Data | Frozen train_v1 and dev_v1; no confirm_test tuning |

Verify actual tokenized contexts and the policy/reference log-prob boundaries. Both policy
loss and KL must condition on the full correction prompt. Correct initial answers must
remain in the population: the model should learn to preserve valid reasoning as well as
fix errors. Kimi must not receive the reference answer or answer-correct flag.

Record resolved configs, prompt versions, dataset hashes, model identifiers, code revision
and any working-tree diff. Existing stage hashes prevent reuse after config/prompt changes;
use a new run name for a changed condition. The date in run names identifies this series;
record actual execution timestamps separately.

## 3. Preview and submit smoke runs

From the repository root:

```bash
python3 rl/zma/exp03_judge_correction/submit.py --name zma-20261206-e03-kimi-smoke --arm kimi --smoke
python3 rl/zma/exp03_judge_correction/submit.py --name zma-20261206-e03-generic-smoke --arm generic --smoke
```

These print plans only. Once inspected, execute the same commands with `--submit`.
The smoke performs four updates and evaluates four dev problems at steps 0 and 4,
under both feedback conditions. It retains 16 training revisions per context.

Smoke acceptance checklist:

- [ ] All four updates finish; checkpoints, evaluations and persisted phases are readable.
- [ ] Exactly one initial attempt per problem is generated across ranks, not one per rank.
- [ ] Each valid training group has 16 revisions with the exact same prompt tokens/context hash.
- [ ] The real GPU forward pass scores only revision target tokens. Prompt tokens are not
      target labels; this does not mean prompt representations have no gradient influence.
- [ ] Initial responses and Kimi text are not mistakenly rewarded as policy-generated revisions.
- [ ] Losses, gradients, KL and response lengths are finite; inspect actual memory/throughput.
- [ ] Inspect at least 20 feedback/revision examples, or all if fewer, including initially
      correct, initially wrong, uncertain feedback, and failed/overflow contexts.
- [ ] Check final-answer scoring, skip masks and evaluation fallbacks by hand.
- [ ] Confirm mixed-reward groups exist. All-equal groups have no policy advantage;
      nonmasked groups may still have KL-only updates.
- [ ] Check saved-stage reuse with a controlled recovery check using the existing platform
      resume workflow. Do not discard checkpoints or rerun unrelated jobs to test this.

If context/memory settings are infeasible, diagnose and record the change, apply matched
solver budgets to both arms, create new run names, and rerun smoke. Do not silently truncate
the initial answer or feedback to make the batch fit. Smoke accuracy is not efficacy evidence.

## 4. Untrained evaluation and formal training

For a full-dev inference-only comparison on the untrained solver:

```bash
python3 rl/zma/exp03_judge_correction/submit.py --name zma-20261206-e03-base-eval --steps 0 --submit
```

This evaluates both conditions at step 0, with no training updates. It measures the effect
of feedback before learning. Each checkpoint/run's two conditions share its saved initial
responses; independently trained models do not share initial responses across runs.

After smoke validation, submit the seed-0 pair:

```bash
python3 rl/zma/exp03_judge_correction/submit.py --name zma-20261206-e03-generic-s0 --arm generic --seed 0 --submit
python3 rl/zma/exp03_judge_correction/submit.py --name zma-20261206-e03-kimi-s0 --arm kimi --seed 0 --submit
```

Repeat with seeds 1 and 2 and matching `s1`/`s2` names after the pilot is healthy.
Do not cherry-pick the best checkpoint: step 144 is the primary endpoint. Retain the
intermediate curves. A job being submitted or exiting successfully is not proof that
all 144 updates and evaluations completed.

## 5. Monitor, recover, and preserve data

```bash
kraken -p obsidian jobs describe -j zma-20261206-e03-kimi-s0
```

Check trainer and worker status, completed updates, GPU memory, throughput, judgment
failures and skip rates. Workers expire after 60 idle minutes, which can happen between
Kimi evaluations of the generic control. Replace expired workers on the SAME run queue:

```bash
python3 rl/zma/exp03_judge_correction/submit.py --name zma-20261206-e03-generic-s0 --arm generic --seed 0 --kind workers --worker-tag retry1 --submit
```

Preserve original config/seed/arm/smoke options when replacing workers. Do not rerun the
whole submission blindly: earlier jobs may still be active after a partial failure.
Submission logs live in `rl/zma/runs/<name>/`, frozen configs in `rl/zma/run_configs/`.
Resume inherits the existing trainer's optimizer-state limitations; record interruptions.

Training artifacts live under:

```text
s3://obsidian-egress-prod-us-east-1/dataprep-output/louislzh/aime/train/<name>/
```

| Artifact | Verify/preserve |
|---|---|
| `chunks/ctrain_<chunk>_initial.jsonl.gz` | Initial response, answer result, token IDs and finish reason |
| `chunks/ctrain_<chunk>_<arm>_contexts.jsonl.gz` | Frozen feedback, full revision context, context hash and skip reason |
| `chunks/ctrain_<chunk>_<arm>_revisions.jsonl.gz` | All revision candidates, including incorrect ones |
| `chunks/c<chunk>.jsonl.gz` | Trainer's saved correction rollout chunk |
| `train_rollouts/step<N>/train/` | Revisions plus correction metadata, rewards, advantages and masks |
| `eval32/step<N>/dev_generic/`, `dev_kimi/` | Eight revisions per dev context and `correction_summary.json` |
| `metrics.jsonl`, checkpoints, training logs | Learning diagnostics and reproducibility |
| S3 `judge_bytask/` and worker outputs | Raw Kimi feedback, parsed verdicts, errors and token usage |

Phase files are JSONL envelopes with a `signature` and a `records` list. Do not read them
as if every outer row were a problem. The `eval32` directory name does not mean 32 samples.
Evaluation stage files are also persisted in chunks; identify them separately from train.
Keep artifact paths in the report and verify remote copies exist, not just local files.

For later corrected-solution SFT, **keep all original data**. Do not retain only one correct
answer at generation time. Future export can select one verified standalone solution per
training problem; retain problem ID, split, source checkpoint, initial response, feedback,
all revisions and answer-check outcomes so it can be reproduced. Do not mix dev evaluation
responses into SFT. Process validation and SFT export are NOT implemented here, and
`answer_ok=true` is not proof that a derivation is suitable for SFT. If splitting provenance
is ambiguous, resolve it against the frozen split files before export.

## 6. Analyze and present results

Download evaluation artifacts into distinct local run directories. For example, use the
following source and destination for the seed-0 control; repeat for the treatment and
other seeds. Avoid downloading checkpoints merely to compute metrics.

```bash
aws s3 sync s3://obsidian-egress-prod-us-east-1/dataprep-output/louislzh/aime/train/zma-20261206-e03-generic-s0/eval32/ rl/zma/runs/zma-20261206-e03-generic-s0/eval32/

python3 rl/zma/exp03_judge_correction/analyze.py \
  --baseline rl/zma/runs/zma-20261206-e03-generic-s0 \
  --run kimi=rl/zma/runs/zma-20261206-e03-kimi-s0 --step 144 --condition kimi
```

Repeat the comparison with `--condition generic`, and for each seed. The analysis script
requires matching problem IDs/sample counts and prints Markdown with 10,000-replicate
paired problem bootstrap intervals. It does not aggregate training seeds or judge process
quality. Implement a small reproducible extension if needed for plots/seed aggregation.

Report initial accuracy, final correction accuracy, wrong→right, right→wrong, feedback
coverage, skipped/fallback contexts, truncation and token costs. Show each seed and the
mean/sample SD across seeds. For an aggregate paired interval, first average each problem's
same-seed treatment-minus-control differences across seeds, then bootstrap problem IDs;
label that interval as conditional on the observed seeds and show seed variability separately.

Failed feedback/overflow contexts use the initial answer as evaluation fallback and stay
in the denominator. Repeated fallback slots are not new generations: exclude them from
revision token cost. Initial generations are shared across the two feedback conditions
within a checkpoint; do not count them twice when totaling costs. Separately report
accuracy on valid correction contexts, not as a replacement for the end-to-end metric.

Use process evaluation and feedback-leakage inspection to qualify conclusions. These
are not automatically implemented: report them as pending unless actually performed.
An agent audit is not human calibration. A higher second-turn score does not establish
better first-attempt solving; show the first-attempt metric explicitly.

Write the dated report to:

```text
rl/zma/exp03_judge_correction/reports/2026-12-06/results.md
```

Include actual execution dates, code/config/artifact links, the full run matrix, per-seed
and aggregate tables, learning curves, representative corrections/regressions, costs,
protocol deviations, limitations and exact reproduction commands. Update the README run
log. Preserve negative and failed runs; use `pending` for missing measurements.

Conclude separately whether (1) specific feedback helps without training, (2) training
improves use of feedback versus the generic-trained control, and (3) first-attempt accuracy
improves without feedback. If uncertainty includes no improvement, state that clearly.

## 7. Prepare real samples after the runs

After evaluation, prepare a reviewable sample pack for the user. Use actual saved outputs,
not invented or rewritten examples. Deliver both:

```text
rl/zma/exp03_judge_correction/reports/2026-12-06/samples.md
rl/zma/exp03_judge_correction/reports/2026-12-06/samples.jsonl
```

Target 20 examples from the step-144 dev evaluation of the Kimi-trained model under Kimi
feedback, pooled across completed seeds. Select four from each category below:

| Category | Definition |
|---|---|
| Wrong → right | Initial answer incorrect, revision correct |
| Right → wrong | Initial answer correct, revision incorrect |
| Wrong → wrong | Both incorrect; include cases where feedback was followed but insufficient |
| Right → right | Initially correct reasoning preserved or improved |
| Failed correction context | Missing/invalid feedback or context overflow; evaluation fallback |

For reproducibility, sort eligible candidates by run name, problem ID and sample index,
then select with random seed 0 within each category. Prefer distinct problems within a
category. Do not choose only the most impressive corrections. If a category has fewer
than four distinct eligible problems, include those available and report the shortage;
do not manufacture failures or silently substitute examples from other checkpoints.
For fallback contexts, include one example per context, not repeated logical revision slots.
Record pool counts and the selection procedure so these illustrative samples are not
mistaken for a representative estimate of success rates.

For each example include:

- Source run, seed, checkpoint, feedback condition, split, problem ID, revision sample
  index, context hash and original artifact location.
- The full problem and reference answer, clearly labeled as review information that
  was not supplied to Kimi during feedback generation.
- The original response, its final-answer result and finish reason.
- The parsed Kimi feedback (and raw-feedback artifact link where available).
- The full selected revision, final-answer result and finish reason. For a fallback,
  explicitly say no revision was generated and show the retained initial answer once.
- A short reviewer explanation of what changed, whether feedback was used, possible
  answer leakage, and any suspected reasoning error. Label this as agent analysis,
  not verified human calibration or an automated process-correctness label.

Make samples.md readable: start with a compact index of category, problem ID and outcome,
then use expandable details for long original responses/feedback/revisions. Keep the
original text intact. Store full source text and metadata in samples.jsonl; do not include
credentials or unrelated environment data. Missing artifacts must be identified as missing.

For five of the selected problems, also show the generic-feedback evaluation of the SAME
Kimi-trained checkpoint and seed, matching the initial-response text/hash. This within-model
comparison shares the initial bank; do not claim that independently trained control models
had identical initial attempts. Use the same revision sample index when available, disclose
that sampling is stochastic, and also report each context's accuracy across all eight
revisions so a single favorable example does not determine the comparison.

This is a dev review pack, **not an SFT dataset**. Do not export these dev examples into
training. Link the sample pack from results.md and the experiment README. Future SFT
candidates must be selected separately from train-only artifacts and process-verified.

## Completion criteria

The task is complete when both formal arms across three seeds are accounted for, their
artifacts are preserved and validated, comparisons and limitations are reported, the real
sample pack is prepared, and the README links the report and samples. If access/capacity prevents completion, deliver the completed
artifacts plus exact blockers and remaining commands. Do not invent results or silently
substitute an easier experiment. No SFT training or new reward variant is part of this run.
