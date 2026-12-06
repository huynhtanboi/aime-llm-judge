# Experiment 03: Judge Feedback → Solver Correction

Date: 2026-12-06 (America/Los_Angeles)

Status: **Initial implementation complete; CPU tests and launch previews passed. No cloud jobs or measured training results.**

Implementation update (2026-12-06): `feedback.py`, `rollout.py`, `config.json`,
`submit.py`, and `analyze.py` now connect to the existing trainer/S3 workers. Both feedback
conditions are evaluated at step 0 and subsequent evaluation checkpoints. See README
for actual commands, artifacts, and remaining GPU checks. The sections below retain the
planned scientific protocol; implementation does not establish its effectiveness.

## 1. Research question

Does training a solver to revise its own answers using specific Kimi feedback improve
correction accuracy beyond training with a generic instruction to check its work?

The primary target is feedback-conditioned correction. Improved first-attempt solving
without feedback is a separate transfer outcome, not an assumed consequence.
Unlike exp01/exp02, this experiment changes the rollout context and trains a second
response. It uses binary outcome reward, not partial credit or beta.

## 2. Primary design

For each training problem q:

1. The current solver generates one initial response y0.
2. Kimi reads q and y0 and returns feedback f. Do not supply the reference answer,
   answer-check result, or a reference solution to Kimi.
3. Freeze the correction context x = (q, y0, f).
4. The current solver samples 16 independent, complete revised solutions from x.
5. Check each revised final answer against the reference answer and assign 0/1 reward.
6. Compute advantages within those 16 revisions and update only revision tokens.

```text
q → current solver → y0 → Kimi → f
                              ↓
                    x = (q, y0, f), fixed
                              ↓
                   16 solver revisions y1_i
                              ↓
                  binary rewards → group advantages
                              ↓
                  update revision-generation policy
```

Refresh initial responses and feedback with each fresh training chunk. Do not repeatedly
train on a permanently frozen bank of mistakes from an old solver. Within a chunk,
freeze y0, f, and the rollout policy until its update completes.

Include initially correct responses as well as incorrect responses. Training only on
incorrect attempts can encourage unnecessary edits and creates an evaluation mismatch.
An initially truncated or answerless response can still be a correction input: preserve
its actual text and finish reason in logs. If its full context cannot fit, skip and record
that context; do not silently shorten it or substitute a different response.

## 3. Feedback contract

Kimi-K2.6 thinking provides concise, actionable mathematical feedback. It identifies
problems in the candidate's own approach rather than prescribing one reference method.
The initial planned schema is:

```json
{
  "assessment": "issues_found",
  "issues": [
    {
      "evidence": "Exact quote from the original response",
      "reason": "Why this inference is invalid or unsupported",
      "suggestion": "What the solver should check or rederive"
    }
  ],
  "instruction": "Recheck the identified issue and give a complete revised solution."
}
```

Allowed assessments: `issues_found`, `no_clear_issue`, `uncertain`.
Use `issues_found` only with at least one supported issue. For `no_clear_issue`, tell the
solver to verify its reasoning and preserve valid conclusions; do not certify correctness.
For `uncertain`, explain the uncertainty without inventing an error. A valid uncertain
assessment is still feedback, not a transport/schema failure; retain it and report its rate.

The feedback should identify error location, reason, and a repair direction. It should not
supply a complete corrected solution or explicitly give the final answer. Kimi may still
infer or indirectly reveal the answer: audit this separately; hiding the reference answer
alone does not prevent leakage. Small local explanations are permitted, but keep feedback
scope consistent and record length. Do not put arbitrary judge output into a system role.
Treat the candidate and returned feedback as data inside a fixed message template.

Validate JSON/schema and exact evidence quotes. For a missing argument, quote the nearby
transition rather than inventing nonexistent text. For answerless responses without a
specific mathematical defect, feedback can request completion without claiming a false error.

First implementation: bounded existing transport/truncation retries; malformed feedback
still fails rather than being guessed or silently replaced with generic feedback. Skip the
entire correction context when no valid feedback can be obtained. Log failure reasons and
counts. Feedback-repair retries are a separate future variant, not silently inherited from
exp02's unimplemented TODO.

## 4. Reward, grouping, and training loss

For revision i:

```text
r_i = 1 if finish_reason == stop and the strict final answer is correct, else 0
A_i = r_i - mean(r_1, ..., r_16)
```

Use the existing strict answer checker. No process-derived reward, improvement bonus,
beta, or direction gate is used in the primary experiment. A revision with a correct
answer and flawed reasoning can still score 1; assess process quality separately.

Each group is keyed by the same problem, initial response, and feedback. Never combine
revisions of different initial attempts or feedback messages into one group merely
because they share a problem ID. With one initial attempt per question, each question
contributes one correction group per chunk.

Use the existing centered-advantage objective without standard-deviation normalization,
fixed loss denominator, and KL regularization. Compute policy probabilities, any old-policy
probabilities, and reference-policy KL under the **same full correction context**.
The loss mask includes only the newly generated revision, excluding q, y0, f, and prompt
formatting. Kimi is frozen and receives no gradient. The first response is context for this
loss, not a positively rewarded trajectory when the revision succeeds. Shared solver weights
still change, so first-attempt behavior can change indirectly and must be evaluated.

Generate a complete revised solution, not an edit patch, to reuse answer checking and
simplify evaluation. Equal-reward groups have zero policy advantage; KL-only behavior
should match the existing trainer. Do not resample until a group becomes mixed.

## 5. Controlled comparisons

### Phase A: Feedback usefulness without training

Freeze a bank of initial responses from the base solver on dev problems. For each same
initial response, compare revisions generated with:

- Generic feedback: a fixed instruction to check the reasoning and return a full solution.
- Kimi feedback: the validated specific feedback described above.

Use identical revision decoding and sample counts. This determines whether feedback is
useful before investing in training. Use no confirm_test problems for prompt tuning.
Do not report this inference-time gain as a training gain.

### Phase B: Two training arms

| Arm | Correction context | Reward | Revision group size |
|---|---|---|---|
| Generic-correction control | q + current solver y0 + fixed generic instruction | 0/1 | 16 |
| Kimi-correction treatment | q + current solver y0 + Kimi feedback | 0/1 | 16 |

Start both from the same solver checkpoint. Match dataset order/seed, initial-response
sampling settings, revision settings, updates, optimizer and evaluation. Initial responses
will diverge once the trained policies diverge; do not claim identical training trajectories.
The ordinary single-turn outcome baseline is an additional reference, not a compute-matched
control. Kimi adds model calls, context tokens, and latency even when update counts match.

Run seed 0 as a pilot, then seeds 1 and 2 after the pipeline is validated. The primary formal
matrix has six training runs. It does not replace the nine-run exp01/exp02 matrix.

## 6. Proposed fixed settings and context budget

These settings are encoded in config.json; GPU capacity still requires a smoke check:

| Setting | Initial value |
|---|---|
| Solver | Qwen3.5-9B, existing non-thinking setup |
| Feedback model | Kimi-K2.6 thinking; freeze model and prompt version |
| Initial responses per problem | 1 |
| Revisions per fixed context | 16 |
| Revision rounds | 1 |
| Training updates / problems per chunk | 144 / 8 |
| Updates per chunk | 1 |
| LR / KL / weight decay | 1e-6 / 0.01 / 0 |
| Advantage / loss denominator | Centered, no std normalization / fixed |
| Initial and revision output caps | Up to 16384 tokens each, subject to verified context capacity |
| Train / evaluation split | train_v1 / dev_v1 |
| Checkpoint and dev evaluation interval | 24 updates |
| Formal seeds | 0, 1, 2 |

For 8 problems per chunk, this means 8 initial generations plus 128 revisions, and up to
8 logical Kimi feedback calls for the treatment, before retries. It is not the same token
budget as 128 single-turn answers.

Before implementation is finalized, verify the solver's configured maximum context supports
q + y0 + feedback + formatting + revision allowance. Also verify Kimi's input/output budget.
If smaller generation caps are necessary, predeclare them and apply identical solver caps
to both arms. Never silently truncate context or rely on the old single-turn token settings.
Record decoding settings separately for initial generation, revision, and judge calls.

## 7. Evaluation and decision criteria

Primary endpoint: final (step 144) two-turn dev answer accuracy under the declared Kimi
feedback protocol. For each evaluated checkpoint, generate one initial attempt per problem,
obtain one feedback item, and sample 8 revisions. Average revision correctness per problem,
then average over problems. Do not select the best of eight using the reference answer and
call that single-revision accuracy.

Evaluate the base, generic-trained, and Kimi-trained solvers under both generic and Kimi
feedback where feasible. This separates inference-time feedback benefit, training benefit,
and dependence on feedback. Use a frozen initial-response/feedback bank as an additional
paired diagnostic to isolate revision skill; the end-to-end primary evaluation uses each
model's own initial responses. Report these evaluations separately.

Report:

- Initial answer accuracy without any feedback.
- Final revision accuracy and its change from initial accuracy.
- Wrong→right rate: correct revisions among initially incorrect contexts; count initially
  truncated/answerless attempts as incorrect and break them out separately.
- Right→wrong rate: incorrect revisions among initially correct contexts.
- Process correctness and joint correctness on an independently evaluated subset or full
  evaluation set; disclose coverage and shared-model bias.
- Feedback schema failures, uncertain assessments, skipped contexts, answer leakage,
  response lengths, truncations, tokens, retries, wall time, and GPU usage when available.

Failed feedback must not disappear from the end-to-end denominator: use the initial answer
as the declared evaluation fallback, report fallback counts, and separately report
conditional accuracy on valid-feedback contexts. Frozen-bank paired comparisons should
use matched contexts with explicit coverage. Training skips and evaluation fallbacks are
different policies and must be reported as such.

Use same-seed differences and paired bootstrap over problem IDs (10,000 replicates,
bootstrap seed 0), retaining all revisions for a problem together. Show all three seeds,
mean and sample SD. Fixed-bank comparisons support stronger pairing than comparisons of
independently generated initial responses. Do not treat revisions as independent problems.

A useful result requires a final-accuracy gain relative to the generic-trained control,
with uncertainty and right→wrong behavior reported. Higher correction accuracy with worse
first-attempt performance is a tradeoff, not an unqualified success. If first-attempt
accuracy does not improve, do not claim independent solving improved.

## 8. Implementation plan

Keep exp01/exp02 behavior unchanged. Prefer an explicit correction rollout path rather
than disguising this as another scalar reward function in their runtime.

- [x] Add a versioned feedback prompt/schema module and planned config for each arm.
- [x] Extend the S3 worker protocol with a distinct correction-feedback task type; hash
      the problem, initial response, model/API parameters and prompt version. Do not
      interpret correction feedback as a taxonomy label or exp02 step verdict.
- [x] Implement initial rollout → feedback retrieval → frozen correction-context construction.
- [x] Implement revision sampling and group IDs tied to that exact context.
- [x] Add revision-only loss masks and compute log-probs/KL with the correct full context.
- [x] Save initial responses, feedback and revisions before updates; restore the same
      context on resume rather than mixing fresh feedback with saved old rollouts.
- [x] Add launch plans and submission entry points only when the two-round pipeline exists.
- [x] Add evaluation for both rounds, generic/Kimi conditions, transition rates and costs.
- [x] Run CPU tests and preview both launch plans.
- [ ] Run a short GPU smoke, the seed-0 pilot, then the remaining seeds.

Tests must cover context/group isolation, initial-response and feedback tokens excluded
from loss, rewards and zero-variance groups, invalid feedback skips, context overflow,
task/version mismatch, resume consistency, evaluation fallback, and correct→wrong cases.
Verify log-prob/KL context and masks on real GPU execution; mocked tests alone cannot
establish training correctness.

Smoke acceptance: four updates complete with finite losses/gradients, saved checkpoints
and evaluation outputs; inspect at least 20 feedback/revision examples or all if fewer.
Show that correction tokens receive gradients while prompt tokens are masked, and that
initial-response/feedback records can be traced to every revision group. Establish whether
there are enough mixed-reward groups for a useful policy signal before full runs.

## 9. Artifacts and reporting

Store each run's resolved config, code snapshot, data hashes, prompt version, job identifiers,
and timestamps. For each context record problem ID, initial text/finish reason/answer result,
feedback raw output and parsed form, source arm, context hash, revision sample IDs, token
counts, final rewards and advantages. Preserve failure records without secrets.

After implementation, add only the files actually needed for feedback, rollout integration,
launching, and tests. This folder now has its own `submit.py` and `config.json`, using the shared cloud launcher
and the trainer's explicit `--correction-config` path. Do not use `--zma-config` for exp03.

Write a dated results report linked from this folder's README, including the full six-run
matrix, paired comparisons, representative corrections and regressions, compute costs,
limitations and exact reproduction commands. Mark missing results as pending.

Deferred variants: joint optimization of both attempts, multi-round feedback, process or
partial-credit rewards, feedback repair retries, and SFT distillation of independently
verified corrected solutions into a solver that no longer needs Kimi. Test these separately
rather than bundling them into the primary comparison.
