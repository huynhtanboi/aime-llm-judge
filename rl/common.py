"""Shared pieces of the RL pipeline: solver prompt, strict answer parsing, problem files, rewards.

Kept free of third-party imports so it runs in the vLLM venv, the training image and on devdsk.
"""
import gzip
import json
import re
import zlib

# ---------------------------------------------------------------------------
# Solver prompt
# ---------------------------------------------------------------------------
# The prompt that produced data/solutions/ is not in the repo. v1 reproduces the visible format of those
# solutions ("Step k:" blocks, final line "ANSWER: N"). Change PROMPT_VERSION whenever the text changes.
PROMPT_VERSION = "v1"
PROMPT_V1 = (
    "Solve the following AIME problem. Reason step by step and write each step as \"Step k: ...\". "
    "The answer is an integer from 0 to 999. "
    "End your response with a final line of the form \"ANSWER: <integer>\".\n\n"
    "Problem:\n{problem}"
)
ENABLE_THINKING = False   # Qwen3.5 non-thinking mode, as in data/solutions/ (no <think> blocks there)


def build_messages(problem):
    return [{"role": "user", "content": PROMPT_V1.format(problem=problem.strip())}]


# ---------------------------------------------------------------------------
# Answers and rewards
# ---------------------------------------------------------------------------
# Strict on purpose: only the last non-empty line counts, and it must be "ANSWER: <int>" (bold, $...$ or
# \boxed{} wrappers allowed). judge.py's extract_model_answer falls back to "last integer in the text",
# which a policy could exploit (a truncated trace ending in the right number would be rewarded).
_ANSWER_LINE = re.compile(
    r"^\W*ANSWER\W*:\s*[*$\s]*(?:\\boxed\{\s*)?(-?\d+)\s*\}?[*$\s.]*$", re.IGNORECASE)


def extract_answer_strict(text):
    """Integer on a final 'ANSWER: N' line, else None."""
    if not text:
        return None
    lines = [ln for ln in text.strip().splitlines() if ln.strip()]
    if not lines:
        return None
    m = _ANSWER_LINE.match(lines[-1].strip())
    return int(m.group(1)) if m else None


def answer_ok(text, gt, finish_reason="stop"):
    """Outcome check used as the RL reward: finished generation and final answer == ground truth."""
    if finish_reason != "stop":
        return False
    pred = extract_answer_strict(text)
    return pred is not None and gt is not None and pred == int(gt)


# Reward of one rollout under each training setting (Yue's two-phase algorithm, plus the RLVR baseline C).
# Labels: GC = answer right & process right, SC = answer right & process wrong, IC = answer wrong.
# Settings A/B need judge labels; C needs only answer_ok. Rollouts outside a setting get None (excluded).
SETTINGS = {
    "A": {"GC": 1.0, "IC": 0.0},
    "B": {"SC": 1.0, "IC": 0.0},
    "C": {"GC": 1.0, "SC": 1.0, "IC": 0.0, "AC": 1.0},   # AC = answer correct, process not judged
    # Added 10/26: the same contrast with the other correct class as an explicit negative instead of excluded.
    # An = process-verified reward (SC earns nothing, like a wrong answer); Bn = its adversarial mirror.
    "An": {"GC": 1.0, "SC": 0.0, "IC": 0.0},
    "Bn": {"SC": 1.0, "GC": 0.0, "IC": 0.0},
}


def outcome_label(ok, process_ok=None):
    """IC if the answer is wrong; otherwise GC/SC from the judge, or AC while no judge label exists."""
    if not ok:
        return "IC"
    if process_ok is None:
        return "AC"
    return "GC" if process_ok else "SC"


# ---------------------------------------------------------------------------
# Files
# ---------------------------------------------------------------------------

def load_problems_jsonl(path):
    """Rows with at least id, problem, answer (rl/data/train_pool.jsonl, data/problems/*.jsonl)."""
    with open(path) as f:
        rows = [json.loads(line) for line in f if line.strip()]
    for r in rows:
        r["answer"] = int(r["answer"])
    return rows


def problem_seed(base_seed, problem_id):
    """Stable per-problem sampling seed (independent of sharding and file order)."""
    return (base_seed * 1_000_003 + zlib.crc32(str(problem_id).encode())) % (2 ** 31)


def read_jsonl_gz(path):
    with gzip.open(path, "rt") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)
