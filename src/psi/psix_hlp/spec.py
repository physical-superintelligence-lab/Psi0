"""The subtask predictor's prompt and answer: what it reads, what it writes, and how an answer is parsed.

Training, evaluation and serving all render through this module, so the model is served the prompt it was
trained on, byte for byte.
"""
from __future__ import annotations

import json
import re
from typing import Any

# ---- the prompt
DONE = "__done__"  # what follows the last step of an episode that ends with the task finished
MEMORY_ITEMS = 10  # newest steps shown: a person's long or looping video would list hundreds
# The system message: identical for every request, so a server can cache it. The request lines follow, those
# that last an episode first, and the image comes last, so the polls of one episode share that prefix.
INSTRUCTIONS = "\n".join([
    "Plan the next step of the task from the steps so far and the image.",
    'Return JSON: {"decision":"continue|switch|done","next_step":string,"progress":int}',
    f'next_step: the step after the current one, or "{DONE}" if none.',
    "progress: percent of the current step done, 0-100.",
])


def text_key(text: str | None) -> str:
    """What makes two step or task texts the same: case, spacing and a final full stop do not count."""

    return " ".join(str(text or "").casefold().strip().rstrip(". ").split())


def render_memory(memory: list[str]) -> str:
    """``memory`` newest first: the step in progress, then the finished ones."""

    items = [f"{n}. {'Started' if n == 1 else 'Finished'} {text.strip().rstrip('.').strip()}"
             for n, text in enumerate(memory[:MEMORY_ITEMS], start=1)]
    return "Memory: " + ("; ".join(items) or "none")


def render_prompt(*, task: str, initial: bool, memory: list[str], agent: str, speed: float) -> str:
    """The request lines. ``agent`` is a robot's embodiment tag, or "human": people are agents, not robots."""

    return "\n".join([f"Task: {task.strip()}", f"Agent: {agent}" if agent == "human" else f"Robot: {agent}",
                      f"Speed: {float(speed):.1f}", f"Init: {'true' if initial else 'false'}", render_memory(memory)])


# ---- the answer
DECISIONS = ("continue", "switch", "done")
DECISION_TO_ID = {decision: i for i, decision in enumerate(DECISIONS)}
ANSWER_KEYS = ("decision", "next_step", "progress")
PROGRESS_ROUNDING = 5  # progress labels are whole percents, rounded to the nearest 5
MAX_ANSWER_TOKENS = 80  # longest answer with margin: training checks it, evaluation and serving stop there


def progress_of(fraction: float) -> int:
    """The progress label of a frame ``fraction`` of the way through its step."""

    percent = round(fraction * 100 / PROGRESS_ROUNDING) * PROGRESS_ROUNDING
    return int(min(max(percent, 0), 100))


def render_answer(decision: str, text: str, progress: int) -> str:
    return json.dumps({"decision": decision, "next_step": text, "progress": int(progress)}, ensure_ascii=False)


def parse_answer(text: str) -> dict[str, Any]:
    """The first JSON object in ``text``, with its keys, decision, step text and progress checked."""

    # A full-width comma between two fields reads as a comma; inside a string it is kept.
    text = re.sub(r'"(?:[^"\\]|\\.)*"|，', lambda m: "," if m.group() == "，" else m.group(), text)
    start = text.find("{")
    if start < 0:
        raise ValueError("no JSON object in the answer")
    answer, _ = json.JSONDecoder().raw_decode(text[start:])
    if not isinstance(answer, dict) or tuple(answer) != ANSWER_KEYS:
        raise ValueError(f"answer keys must be {', '.join(ANSWER_KEYS)} in order")
    if answer["decision"] not in DECISIONS:
        raise ValueError(f"invalid decision: {answer['decision']!r}")
    if not isinstance(answer["next_step"], str) or not answer["next_step"].strip():
        raise ValueError("next_step must be a non-empty string")
    progress = answer["progress"]
    if isinstance(progress, bool) or not isinstance(progress, int) or not 0 <= progress <= 100:
        raise ValueError("progress must be an integer from 0 to 100")
    return {**answer, "next_step": answer["next_step"].strip()}
