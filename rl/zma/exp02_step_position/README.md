# Experiment 02: First-error step position

[详细实验设计（2026-12-06）](DESIGN.md)

Kimi segments the raw solution into semantic steps and judges them in one call. Python validates exact, ordered source coverage; solver numbering is not required. Prompt version: `step-position-v2-semantic`.

Wrong: beta * (k - 1) / T. Correct: 1. Select first or first unrepaired error via boundary.

Edit a COPY of `config.json` per run. Kimi-K2.6 thinking and the S3 backend are already configured.
The default beta is 0.5, seed is 0. Shared protocol and environment instructions:
[../README.md](../README.md).

```bash
# Preview the cloud plan; add --submit to launch.
python3 rl/zma/exp02_step_position/submit.py --name zma-step-position-s0
```

## Run log

| Arm | Seed | Beta | Status | Accuracy / joint correctness | Output |
|---|---:|---:|---|---|---|
| Outcome baseline | 0/1/2 | 0 | Planned; not trained | Not measured | — |
| Proposed reward | 0/1/2 | 0.5 | Planned; not trained | Not measured | — |
| Shuffled wrong-answer reward | 0/1/2 | 0.5 | Follow-up; not trained | Not measured | — |

CPU fixture tests have been run; they do not establish model improvement.

To create cloud jobs, add `--submit`. For a four-update pipeline test, add `--smoke`.
See the parent README for worker replacement and matched-baseline commands.
