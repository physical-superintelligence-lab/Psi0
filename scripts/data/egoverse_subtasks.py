"""The per-frame subtask columns of a human episode, from its steps: ``subtask_prompt``, ``sub_task_index``,
``sub_goal_frame_index``, ``sub_task_delta``, ``next_subtask`` and ``prev_subtask``."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pyarrow as pa

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from psi.psix_hlp.spec import DONE  # noqa: E402


def subtask_columns(segments: list[tuple[int, int, str]] | None, length: int, fps: float,
                    done: bool) -> dict[str, pa.Array]:
    """The per-frame subtask columns; an unannotated episode's are blank and its goal is its last frame."""

    if not segments:
        frames = np.arange(length)
        return {"subtask_prompt": pa.array([""] * length), "next_subtask": pa.array([""] * length),
                "prev_subtask": pa.array([""] * length), "sub_task_index": pa.array(np.zeros(length, np.int64)),
                "sub_goal_frame_index": pa.array(np.full(length, length - 1, np.int64)),
                "sub_task_delta": pa.array(((length - 1 - frames) / fps).astype(np.float32))}
    index = np.empty(length, np.int64)
    goal = np.empty(length, np.int64)
    current, following, previous = [""] * length, [""] * length, [""] * length
    for number, (start, end, text) in enumerate(segments):
        last = number == len(segments) - 1
        index[start:end], goal[start:end] = number, end - 1
        current[start:end] = [text] * (end - start)
        following[start:end] = [(DONE if done else "") if last else segments[number + 1][2]] * (end - start)
        previous[start:end] = [segments[number - 1][2] if number else ""] * (end - start)
    delta = ((goal - np.arange(length)) / fps).astype(np.float32)
    return {"subtask_prompt": pa.array(current), "next_subtask": pa.array(following),
            "prev_subtask": pa.array(previous), "sub_task_index": pa.array(index),
            "sub_goal_frame_index": pa.array(goal), "sub_task_delta": pa.array(delta)}
