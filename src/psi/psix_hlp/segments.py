"""The subtask segments of a dataset: every annotated episode cut where its subtask changes.

Training needs only the segment boundaries and the text constant inside each, so a dataset's parquet
files are scanned once and the segments cached. An episode whose annotation breaks a rule below is left
out and counted under that rule, never repaired.
"""
from __future__ import annotations

import fcntl
import gzip
import hashlib
import json
import math
import multiprocessing
import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from psi.psix_hlp.spec import DONE, text_key

# Part of the cache key: an index is rebuilt by itself when the rules in this file change.
_RULES = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
HLP_COLUMNS = ("frame_index", "task_index", "task_description", "subtask_prompt", "next_subtask", "prev_subtask",
               "sub_task_index", "sub_task_delta")
EGO_VIDEO = "observation.images.egocentric"


@dataclass(frozen=True)
class Task:
    index: int
    name: str  # tasks.jsonl "task"
    description: str
    category: str


@dataclass(frozen=True)
class Episode:
    index: int
    uid: str
    task: int
    length: int
    speed: float
    video: str


@dataclass(frozen=True)
class Segment:
    """One subtask of an episode: frames ``first..last``, the last being the subtask's goal."""

    episode: int
    index: int
    first: int
    last: int
    history: tuple[str, ...]  # this subtask and every one before it, oldest first
    next: str  # the following subtask, DONE when the episode ends done, "" when its end is not annotated

    @property
    def text(self) -> str:
        return self.history[-1]

    @property
    def is_first(self) -> bool:
        return self.index == 0

    @property
    def is_last(self) -> bool:
        return self.next == DONE


@dataclass(frozen=True)
class Dataset:
    root: str
    fps: float
    agent: str  # the prompt's robot: the embodiment tag, or "human"
    canvas: tuple[int, int]  # (W, H) the image is resized to
    tasks: dict[int, Task]
    episodes: dict[int, Episode]
    segments: tuple[Segment, ...]
    # Annotated episodes left out, by rule; "long_step": steps over max_subtask_seconds; "repeated_step": step
    # chains dropped because they repeat a step.
    rejected: dict[str, int]


def speed_bin(frames: int, fps: float) -> float:
    """The prompt's Speed: an episode's length in 30 fps frames, rounded to a multiple of 500, at least 500."""

    return float(max(500, int(frames * 30 / fps / 500 + 0.5) * 500))


def canvas_for(height: int, width: int) -> tuple[int, int]:
    """16:9 cameras (ZED) are seen at 480x270, 4:3 ones (RealSense) at 320x240."""

    return (480, 270) if width / height > 1.5 else (320, 240)


def load_dataset(root: str | Path, cache: str | Path, *, workers: int = 8) -> Dataset:
    """``root``'s segments from the cache, scanned and cached first when missing (once across processes)."""

    root = Path(root)
    psix = hashlib.sha256((root / "meta" / "psix.json").read_bytes()).hexdigest()
    key = hashlib.sha256(f"{_RULES}:{os.path.realpath(root)}:{psix}".encode()).hexdigest()[:16]
    path = Path(cache) / f"{root.parent.name}-{root.name}-{key}.json.gz"
    if not path.is_file():
        if multiprocessing.parent_process() is not None:
            # A spawned scan worker re-imports an unguarded __main__ and would wait on its parent's lock forever.
            raise RuntimeError(f"{root}: segment index requested from a subprocess; guard the calling script with "
                               "`if __name__ == '__main__':`")
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path.with_suffix(".lock"), "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not path.is_file():
                body = _scan(root, workers)
                partial = path.with_name(f".{path.name}.{os.getpid()}")
                with gzip.open(partial, "wt") as handle:
                    json.dump(body, handle)
                partial.replace(path)
    with gzip.open(path, "rt") as handle:
        body = json.load(handle)
    return Dataset(
        root=str(root),
        fps=body["fps"],
        agent=body["agent"],
        canvas=tuple(body["canvas"]),
        tasks={int(k): Task(**v) for k, v in body["tasks"].items()},
        episodes={int(k): Episode(**v) for k, v in body["episodes"].items()},
        segments=tuple(Segment(**{**row, "history": tuple(row["history"])}) for row in body["segments"]),
        rejected=body["rejected"],
    )


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _scan(root: Path, workers: int) -> dict[str, Any]:
    info = json.loads((root / "meta" / "info.json").read_text())
    meta = json.loads((root / "meta" / "psix.json").read_text())
    if not meta["capabilities"]["hlp"]:
        raise ValueError(f"{root}: meta/psix.json says the dataset lacks the subtask columns training reads")
    tasks = {
        int(row["task_index"]): Task(int(row["task_index"]), str(row.get("task", "")),
                                     str(row.get("description", "")).strip(), str(row.get("category", "")).strip())
        for row in read_jsonl(root / "meta" / "tasks.jsonl")
    }
    chunk = int(info.get("chunks_size", 1000))
    episodes = {}
    for row in read_jsonl(root / "meta" / "episodes.jsonl"):
        index = int(row["episode_index"])
        record = meta["episodes"][str(index)]
        episodes[index] = Episode(
            index=index, uid=record["uid"], task=int(row["tasks"][0]), length=int(row["length"]),
            speed=float(record["speed"]),
            video=str(root / info["video_path"].format(episode_chunk=index // chunk, video_key=EGO_VIDEO,
                                                       episode_index=index)))
    skipped = meta["skipped_episodes"]  # episode_index: why no model uses it
    annotated = [i for i in sorted(episodes) if meta["episodes"][str(i)]["annotated"] and str(i) not in skipped]
    jobs = [(str(root / info["data_path"].format(episode_chunk=i // chunk, episode_index=i)), episodes[i],
             tasks, float(info["fps"]), meta["terminal_is_done"]) for i in annotated]
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        results = list(pool.map(_episode_segments, jobs, chunksize=64))
    segments, rejected = [], Counter(skipped.values())
    limit = math.inf if meta["max_subtask_seconds"] is None else meta["max_subtask_seconds"] * float(info["fps"])
    for result in results:
        if isinstance(result, str):
            rejected[result] += 1
            continue
        runs = _runs(result, limit)
        rejected["long_step"] += len(result) - sum(len(run) for run, _ in runs)
        if meta["no_repeated_steps"]:
            kept = [(run, end) for run, end in runs if len({text_key(s.text) for s in run}) == len(run)]
            rejected["repeated_step"] += len(runs) - len(kept)
            runs = kept
        segments += [asdict(segment) for run, end in runs for segment in _chain(run, end)]
    rejected = +rejected  # drop zero counts
    shape = info["features"][EGO_VIDEO]["shape"]
    return {
        "fps": float(info["fps"]),
        "agent": "human" if meta["agent"] == "human" else meta["embodiment_tag"],
        "canvas": canvas_for(int(shape[0]), int(shape[1])),
        "tasks": {k: asdict(v) for k, v in tasks.items()},
        "episodes": {k: asdict(v) for k, v in episodes.items()},
        "segments": segments,
        "rejected": dict(rejected),
    }


def _runs(segments: list[Segment], max_frames: float) -> list[tuple[list[Segment], str]]:
    """The runs of an episode's steps between steps longer than ``max_frames``, each with what follows it: a run
    that a long step ends has an unannotated end (""), so its last step gives no samples."""

    runs, run = [], []
    for segment in segments:
        if segment.last - segment.first + 1 > max_frames:
            runs.append((run, ""))
            run = []
        else:
            run.append(segment)
    runs.append((run, segments[-1].next))
    return [(run, end) for run, end in runs if run]


def _chain(run: list[Segment], end: str) -> list[Segment]:
    """``run`` labelled as an episode of its own: Memory starts at its first step."""

    texts = [s.text for s in run]
    return [replace(s, index=k, history=tuple(texts[:k + 1]), next=texts[k + 1] if k + 1 < len(run) else end)
            for k, s in enumerate(run)]


def _episode_segments(job: tuple[str, Episode, dict[int, Task], float, bool]) -> list[Segment] | str:
    """Read the episode's step columns, check them, and cut it into segments; or the rule its annotation breaks."""

    path, episode, tasks, fps, terminal_is_done = job
    if not Path(episode.video).is_file():
        return "missing_video"
    table = pq.read_table(path, columns=list(HLP_COLUMNS)).to_pydict()
    for name in ("task_description", "subtask_prompt", "next_subtask", "prev_subtask"):
        table[name] = [str(value or "").strip() for value in table[name]]
    table["sub_task_delta"] = [float("nan") if d is None else float(d) for d in table["sub_task_delta"]]
    text, index, n = table["subtask_prompt"], table["sub_task_index"], len(table["frame_index"])
    # A step starts where the step number or the text changes.
    starts = [0] + [k for k in range(1, n) if index[k] != index[k - 1] or text[k] != text[k - 1]] + [n]
    return _check(table, starts, episode, tasks.get(episode.task), fps, terminal_is_done) \
        or _cut(table, starts, episode, terminal_is_done)


def _check(table: dict[str, list], starts: list[int], episode: Episode, task: Task | None, fps: float,
           terminal_is_done: bool) -> str | None:
    """The first rule the episode's annotation breaks, or None. The rules:

    * the frames are the ones the metadata lists; the task is constant and is the one of tasks.jsonl;
    * every frame has a step text and a finite, non-negative delta;
    * the steps are numbered 0, 1, 2, ...; inside a step, ``next`` and ``prev`` are constant;
    * ``prev`` and ``next`` name the neighbouring steps, and no step follows itself;
    * the delta reaches the step's last frame, within 2 frames;
    * the last step ends as the dataset says: done, or with its end not annotated.
    """

    text, after, before = table["subtask_prompt"], table["next_subtask"], table["prev_subtask"]
    delta, index, n = table["sub_task_delta"], table["sub_task_index"], len(table["frame_index"])
    if n != episode.length or table["frame_index"] != list(range(n)):
        return "frames_mismatch"
    if set(table["task_index"]) != {episode.task} or task is None \
            or set(table["task_description"]) != {task.description}:
        return "task_mismatch"
    if not all(text) or not all(math.isfinite(d) and d >= -1e-4 for d in delta):
        return "blank_step_or_bad_delta"
    steps = list(zip(starts[:-1], starts[1:]))
    for k, (lo, hi) in enumerate(steps):
        if index[lo] != k:
            return "step_numbering"
        if any(t != after[lo] for t in after[lo:hi]) or any(t != before[lo] for t in before[lo:hi]):
            return "next_or_prev_changes_in_step"
        if before[lo] != (text[steps[k - 1][0]] if k else ""):
            return "neighbour_mismatch"
        if after[lo] and after[lo] != DONE and text_key(text[lo]) == text_key(after[lo]):
            return "step_follows_itself"
        if abs(lo + round(delta[lo] * fps) - (hi - 1)) > 2:  # the goal is the step's last frame
            return "delta_mismatch"
    if any(after[lo] != text[following] for (lo, _), (following, _) in zip(steps, steps[1:])):
        return "neighbour_mismatch"
    if after[steps[-1][0]] not in ((DONE,) if terminal_is_done else ("", DONE)):
        return "end_mismatch"
    return None


def _cut(table: dict[str, list], starts: list[int], episode: Episode, terminal_is_done: bool) -> list[Segment]:
    """One segment per step; an episode whose end is not annotated leaves its last step without a ``next``."""

    text, after = table["subtask_prompt"], table["next_subtask"]
    segments = [Segment(episode=episode.index, index=k, first=lo, last=hi - 1,
                        history=tuple(text[s] for s in starts[:k + 1]), next=after[lo])
                for k, (lo, hi) in enumerate(zip(starts[:-1], starts[1:]))]
    if not terminal_is_done:
        segments[-1] = replace(segments[-1], next="")
    return segments
