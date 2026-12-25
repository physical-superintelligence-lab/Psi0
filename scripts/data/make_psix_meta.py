"""Write ``meta/psix.json`` for a LeRobot dataset: what the subtask predictor and the image world model need
beyond the LeRobot files, which this script reads and never changes.

    python scripts/data/make_psix_meta.py <dataset> --agent g1 --camera zed_mini_neck --control teleop \
        [--camera-by-task 'pick_place_standing_*=zed_mini'] [--embodiment-tag TAG] [--anchor-every N] \
        [--min-episode-seconds S] [--max-subtask-seconds S] [--no-repeated-steps] [--skip-task PATTERN ...] \
        [--name NAME] [--out PATH] [--workers N]

``<dataset>`` holds ``meta/{info.json,episodes.jsonl,tasks.jsonl}``, ``data/`` and ``videos/``. The
metadata records how the frames were captured (agent, camera, control), each episode's speed and
unique id, which episodes no model uses, and which training uses the dataset supports, judged from its
parquet columns.
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import math
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import pyarrow.parquet as pq

from psi.psix_hlp.segments import EGO_VIDEO, HLP_COLUMNS, read_jsonl, speed_bin
from psi.psix_hlp.spec import DONE, text_key

AGENTS = ("g1", "h1", "human")
CAMERAS = ("zed_mini", "zed_mini_neck", "realsense", "egocentric_cam", "aria", "vision_pro")
CONTROLS = ("teleop", "natural")


def scan_episode(path: Path) -> dict:
    """The episode's columns, frame count, whether any frame names a subtask or a pause, and how its last
    subtask ends."""

    handle = pq.ParquetFile(path)
    columns = handle.schema_arrow.names
    frames = handle.metadata.num_rows
    annotated, paused, terminal = False, False, None
    if "subtask_prompt" in columns:
        table = handle.read(columns=[c for c in ("subtask_prompt", "next_subtask") if c in columns])
        texts = {str(text or "").strip() for text in table["subtask_prompt"].to_pylist()} - {""}
        # "No action" names no step: an episode with it is listed under skipped_episodes.
        annotated, paused = bool(texts), any(text_key(text) == text_key("No action") for text in texts)
        if annotated and "next_subtask" in columns and frames:
            terminal = "done" if str(table["next_subtask"][-1].as_py() or "").strip() == DONE else "open"
    return {"columns": columns, "frames": frames, "annotated": annotated, "paused": paused, "terminal": terminal}


def skip_reason(record: dict, scan: dict, placeholders: set[int], listed: set[int]) -> str | None:
    tasks = {int(task) for task in record.get("tasks", [])}
    if tasks & placeholders:
        return "placeholder_task"
    if tasks & listed:
        return "listed_task"
    return "pause" if scan["paused"] else None


def task_cameras(tasks: list[dict], camera: str, overrides: dict[str, str]) -> dict[str, str]:
    """Each task index whose camera differs from ``camera``, matched by task name against glob patterns."""

    cameras = {}
    for pattern, override in overrides.items():
        matched = [t for t in tasks if fnmatch.fnmatchcase(str(t.get("task", "")), pattern)]
        if not matched:
            raise ValueError(f"--camera-by-task {pattern!r} matches no task")
        for task in matched:
            if override != camera:
                cameras[str(task["task_index"])] = override
    return dict(sorted(cameras.items(), key=lambda item: int(item[0])))


def embodiment(episodes: list[dict], given: str | None) -> str:
    if given:
        return given
    tags = {str(e["embodiment_tag"]) for e in episodes if e.get("embodiment_tag")}
    if len(tags) != 1:
        raise ValueError(f"episodes.jsonl has embodiment tags {sorted(tags)}; pass --embodiment-tag")
    return tags.pop()


def make_meta(
    root: Path,
    *,
    agent: str,
    camera: str,
    control: str,
    camera_by_task: dict[str, str] | None = None,
    embodiment_tag: str | None = None,
    anchor_every: int = 1,
    min_episode_seconds: float = 3.0,
    max_subtask_seconds: float | None = None,
    no_repeated_steps: bool = False,
    skip_tasks: list[str] | None = None,
    name: str | None = None,
    workers: int = 8,
) -> dict:
    for value, allowed, flag in ((agent, AGENTS, "agent"), (camera, CAMERAS, "camera"), (control, CONTROLS, "control"),
                                 *((c, CAMERAS, "camera-by-task") for c in (camera_by_task or {}).values())):
        if value not in allowed:
            raise ValueError(f"--{flag} {value!r} not in {allowed}")
    if anchor_every < 1:
        raise ValueError("--anchor-every must be positive")
    if not math.isfinite(min_episode_seconds) or min_episode_seconds < 0:
        raise ValueError("--min-episode-seconds must be finite and nonnegative")

    info = json.loads((root / "meta" / "info.json").read_text())
    if EGO_VIDEO not in info.get("features", {}):
        raise ValueError(f"{root}: info.json has no {EGO_VIDEO} feature")
    fps = float(info["fps"])
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("info.json fps must be finite and positive")
    episodes = sorted(read_jsonl(root / "meta" / "episodes.jsonl"), key=lambda e: int(e["episode_index"]))
    tasks = read_jsonl(root / "meta" / "tasks.jsonl")

    chunk = int(info.get("chunks_size", 1000))
    paths = [root / info["data_path"].format(episode_chunk=int(e["episode_index"]) // chunk,
                                             episode_index=int(e["episode_index"])) for e in episodes]
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} episode parquet files missing, e.g. {missing[0]}")
    if workers > 1:
        with ProcessPoolExecutor(workers) as pool:
            scans = list(pool.map(scan_episode, paths, chunksize=32))
    else:
        scans = [scan_episode(path) for path in paths]

    for record, scan in zip(episodes, scans):
        if scan["frames"] != int(record["length"]):
            raise ValueError(f"episode {record['episode_index']}: {scan['frames']} frames, "
                             f"episodes.jsonl says {record['length']}")
    shared = set.intersection(*(set(scan["columns"]) for scan in scans)) if scans else set()
    future = {"episode_index", "frame_index", "timestamp", "task_index"}
    goal = future | {"subtask_prompt", "sub_task_index", "sub_goal_frame_index"}
    annotated = [scan for scan in scans if scan["annotated"]]
    open_ends = sum(scan["terminal"] == "open" for scan in annotated)
    # This annotation names no task: its episodes are listed under skipped_episodes.
    placeholders = {int(t["task_index"]) for t in tasks if text_key("Everyday human activity.") in
                    {text_key(t.get(field, "")) for field in ("task", "description")}}
    listed = set()
    for pattern in skip_tasks or []:
        matched = {int(t["task_index"]) for t in tasks if fnmatch.fnmatchcase(str(t.get("task", "")), pattern)}
        if not matched:
            raise ValueError(f"--skip-task {pattern!r} matches no task")
        listed |= matched
    skipped = {str(record["episode_index"]): reason for record, scan in zip(episodes, scans)
               if (reason := skip_reason(record, scan, placeholders, listed))}
    for record in episodes:
        if int(record["length"]) <= min_episode_seconds * fps:
            skipped.setdefault(str(record["episode_index"]), "short_episode")

    name = name or f"{root.parent.name}/{root.name}"
    return {
        "format": "psix-meta/1",
        "name": name,
        "agent": agent,
        "embodiment_tag": embodiment(episodes, embodiment_tag),
        "control": control,
        "camera": camera,
        "task_cameras": task_cameras(tasks, camera, camera_by_task or {}),
        "anchor_every": anchor_every,
        "min_episode_seconds": min_episode_seconds,  # whole episode must be strictly longer
        "terminal_is_done": bool(annotated) and open_ends == 0,
        "max_subtask_seconds": max_subtask_seconds,  # a longer subtask is not used as one; None: no limit
        # A chain of steps that repeats one (a loop: stack, remove, stack ...) is not used for planning.
        "no_repeated_steps": no_repeated_steps,
        "capabilities": {
            "imgwm_future": future <= shared,
            "imgwm_goal": goal <= shared and bool(annotated),
            "hlp": set(HLP_COLUMNS) <= shared and bool(annotated),
        },
        "episodes_total": len(episodes),
        "episodes_annotated": len(annotated),
        "episodes_open_ended": open_ends,
        "speed_rule": "max(500, round_half_up(frames_at_30fps / 500) * 500)",
        "skipped_episodes": skipped,  # episode_index: why no model uses it
        "episodes": {
            str(record["episode_index"]): {
                "speed": speed_bin(int(record["length"]), fps),
                "uid": str(record.get("episode_unique_id") or f"{name}/{record['episode_index']}"),
                "annotated": scan["annotated"],
            }
            for record, scan in zip(episodes, scans)
        },
        "source": {
            "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "script": "scripts/data/make_psix_meta.py",
        },
    }


def write_json(meta: dict, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    partial = out.with_name(f".{out.name}.partial")
    partial.write_text(json.dumps(meta, indent=1, ensure_ascii=False) + "\n")
    partial.replace(out)


def parse_overrides(pairs: list[str]) -> dict[str, str]:
    overrides = {}
    for pair in pairs:
        pattern, sep, camera = pair.partition("=")
        if not sep or not pattern or not camera:
            raise ValueError(f"--camera-by-task expects PATTERN=CAMERA, got {pair!r}")
        overrides[pattern] = camera
    return overrides


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--agent", required=True, choices=AGENTS)
    parser.add_argument("--camera", required=True, choices=CAMERAS)
    parser.add_argument("--control", required=True, choices=CONTROLS)
    parser.add_argument("--camera-by-task", action="append", default=[], metavar="PATTERN=CAMERA",
                        help="cameras of the tasks whose name matches a glob pattern")
    parser.add_argument("--embodiment-tag", help="default: the one tag in episodes.jsonl")
    parser.add_argument("--anchor-every", type=int, default=1, help="an image-WM anchor every this many frames")
    parser.add_argument("--min-episode-seconds", type=float, default=3.0,
                        help="both models skip entire episodes at or below this duration (default: 3)")
    parser.add_argument("--max-subtask-seconds", type=float, help="a longer subtask is not used as one")
    parser.add_argument("--no-repeated-steps", action="store_true", help="drop step chains that repeat a step")
    parser.add_argument("--skip-task", action="append", default=[], metavar="PATTERN",
                        help="no model uses the episodes of tasks whose name matches (e.g. do/undo loops)")
    parser.add_argument("--name", help="default: <parent>/<dataset directory>")
    parser.add_argument("--out", type=Path, help="default: <dataset>/meta/psix.json")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    meta = make_meta(args.dataset, agent=args.agent, camera=args.camera, control=args.control,
                     camera_by_task=parse_overrides(args.camera_by_task), embodiment_tag=args.embodiment_tag,
                     anchor_every=args.anchor_every, min_episode_seconds=args.min_episode_seconds,
                     max_subtask_seconds=args.max_subtask_seconds,
                     no_repeated_steps=args.no_repeated_steps, skip_tasks=args.skip_task, name=args.name,
                     workers=args.workers)
    out = args.out or args.dataset / "meta" / "psix.json"
    write_json(meta, out)
    print(f"{out}: {meta['episodes_annotated']}/{meta['episodes_total']} episodes annotated, "
          f"capabilities {meta['capabilities']}, terminal_is_done={meta['terminal_is_done']}")


if __name__ == "__main__":
    main()
