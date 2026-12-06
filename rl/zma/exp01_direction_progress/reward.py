"""Direction/progress reward mapping; no training dependencies."""
import math
from .judge import PROMPT_VERSION

def reward(mode, beta, correct, finished, verdict):
    if mode not in ("outcome", "outcome_progress", "direction_gate"):
        raise ValueError("Unknown reward mode")
    if not math.isfinite(beta) or not 0 <= beta < 1:
        raise ValueError("Beta must be finite and in [0, 1)")
    if not finished:
        return 0.0
    if mode == "outcome":
        return float(correct)
    if mode == "outcome_progress" and correct:
        return 1.0
    if verdict.get("judge_error"):
        return None
    if verdict.get("prompt_version") != PROMPT_VERSION:
        raise ValueError("Expected v2 judgment; do not reinterpret old 0-3 levels")
    direction, level = verdict["direction"], verdict["progress_level"]
    if direction not in ("viable", "invalid", "unclear"):
        raise ValueError("Invalid direction label")
    if level is not None and (type(level) is not int or level not in range(5)):
        raise ValueError("Invalid progress level")
    if direction == "unclear":
        return None
    if direction == "invalid":
        return 0.0
    if correct:  # Direction gate accepts correct answers on viable routes.
        return 1.0
    if level is None or level == 4:  # Full correctness contradicts rule-checked failure.
        return None
    return beta * level / 4
