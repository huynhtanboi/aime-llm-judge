# Experiment 03: Judge Correction

Updated: 2026-12-06. **Implemented and CPU-tested; GPU/cloud smoke and mathematical feedback quality remain unverified.**

[Design and implementation plan](PLAN.md)

[Remote agent execution guide — 2026-12-06](2026-12-06_remote_agent_guide.md)

One current-policy initial response per problem → fixed feedback → 16 complete revisions.
Binary outcome GRPO updates revision tokens only. Initial text and feedback are prompt
context, including for reference-policy KL. No partial-credit beta is used.

## Run from the repository root

```bash
# Preview first; add --submit to create jobs on the configured cloud dev machine.
python3 rl/zma/exp03_judge_correction/submit.py --name zma-20261206-e03-kimi-smoke --arm kimi --smoke
python3 rl/zma/exp03_judge_correction/submit.py --name zma-20261206-e03-generic-smoke --arm generic --smoke

# Phase A: evaluate the untrained model with both feedback conditions, no updates.
python3 rl/zma/exp03_judge_correction/submit.py --name zma-20261206-e03-base-eval --steps 0

# Formal run: repeat for seeds 1 and 2 with new names after smoke validation.
python3 rl/zma/exp03_judge_correction/submit.py --name zma-20261206-e03-kimi-s0 --arm kimi --seed 0
python3 rl/zma/exp03_judge_correction/submit.py --name zma-20261206-e03-generic-s0 --arm generic --seed 0
```

Default evaluation uses **both generic and Kimi feedback**, at step 0 and every 24 updates.
Thus even generic-training jobs launch Kimi workers for evaluation. To run generic-only
training/evaluation without workers, copy config.json, set `feedback_arm` to `generic` and
`eval_feedback_arms` to `["generic"]`, then pass `--config PATH`.
Do not use `--baseline`: the matched control is `--arm generic`.

The shared launcher freezes the config and uses the existing Kraken/S3 scripts.
For worker replacement, preserve the original arm/config/seed/smoke settings and use
`--kind workers --worker-tag retry1 --submit`. Workers idle out after 60 minutes;
monitor them during long generic-training intervals. vLLM remains awake while waiting
for feedback between turns; its weights must be preserved until revisions are sampled.

## Context, failures, and recovery

- Initial and revision generation caps: 16384 tokens each; solver context: 49152 tokens.
  These are explicit config values, not a verified memory guarantee on the selected GPU.
- Check full tokenized context plus output allowance before generating. Never silently
  truncate old reasoning/feedback. Overflow skips a context and is counted.
- Malformed/missing feedback skips the training group. No invented feedback or score.
  A structurally valid `uncertain` assessment is retained.
- Evaluation uses the initial answer as fallback for failed contexts, preserving its
  denominator; each logical revision slot records `correction_fallback=true`.
- Request/truncation retries use the existing worker. Feedback-format repair retries
  remain deferred. Raw Kimi feedback is saved in worker verdict rows.
- Initial responses, frozen feedback contexts, and revisions are separately persisted
  under `chunks/`. Stage hashes reject changed configs/prompts; unreadable correction
  state fails instead of silently resampling. Resume still inherits the original
  trainer's optimizer-state limitations.

## Outputs and analysis

Under the normal `train/<name>/` S3 prefix:

- `chunks/`: resumable initial/context/revision stages, including prompt IDs and feedback.
- `train_rollouts/`: revision samples plus correction metadata and reward/mask fields.
- `eval32/step<N>/dev_generic/` and `dev_kimi/`: evaluation shards and
  `correction_summary.json` (initial/final accuracy, transitions, fallbacks and token counts).
- `metrics.jsonl`: training metrics plus correction diagnostics.

Each checkpoint's two evaluation conditions share the same initial-response bank within
that run. Independently trained models generate their own initial banks. The standalone
`--steps 0` run supplies the untrained feedback comparison. Cross-model frozen-bank
replay, automated process-quality judging and aggregate multi-seed plots remain follow-ups.

After downloading the baseline and treatment run directories:

```bash
python3 rl/zma/exp03_judge_correction/analyze.py \
  --baseline /path/to/generic-run --run kimi=/path/to/kimi-run --step 144 --condition kimi
```

This prints a Markdown comparison with paired problem bootstrap intervals. Use matched
seeds; keep all seed results. Joint correctness and feedback answer-leakage audits need
separate review. The script does not fabricate these metrics.

## Verification and run log

```bash
python3 -B -m unittest discover -s rl/zma/tests -v
```

CPU tests exercise feedback validation, raw-solution tasks without reference answers,
context grouping, resume reuse, overflow/fallback behavior, loss-target slicing and launch
plans. They do not establish real GPU gradients, throughput or cloud authorization.
Run the smoke before formal jobs and inspect actual loss masks and 20 feedback examples.

| Arm | Seeds | Status | Results |
|---|---|---|---|
| Generic-correction control | 0, 1, 2 | Implemented; not trained | Pending |
| Kimi-correction treatment | 0, 1, 2 | Implemented; not trained | Pending |
