#!/usr/bin/env python3
"""Convert raw EgoDex (hdf5 + mp4) into the PsiX ``egodex_psix`` LeRobot pretrain pack.

Source layout (one episode = <N>.hdf5 + <N>.mp4):

    <egodex>/{part1..part5,extra,test}/<task_name>/<N>.hdf5
        actions_48d[T, 48]        precomputed by src/h_rdt/datasets/pretrain/precompute_48d_actions.py
        transforms/camera[T,4,4]  camera extrinsic
        attrs llm_type / which_llm_description / llm_description(2)   task prompt
    <egodex>/.../<N>.mp4          1920x1080 egocentric video

Target (tag egodex_psix, what EgodexPsixRepackTransform reads):

    action[48]  camera_extrinsic[16]  task_description + blank subtask / sub-goal columns
    videos/chunk-XXX/observation.images.egocentric/episode_XXXXXX.mp4   480x270 h264 (ffmpeg)
    meta/{info.json, modality.json, episodes.jsonl, tasks.jsonl, episodes_stats.jsonl, stats.json}

Resumable: episodes already present in data/ + videos/ + episodes_stats.jsonl are skipped.

Usage:
    PYTHONPATH=src python scripts/data/raw_egodex_to_psix_lerobot.py \\
        --data-root /mnt/beegfs/datasets/egodex --out /mnt/beegfs/datasets/psix/lerobot/egodex
    PYTHONPATH=src python scripts/data/raw_egodex_to_psix_lerobot.py \\
        --data-root /mnt/beegfs/datasets/egodex --out .../egodex_test --parts test
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import subprocess
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List

import h5py
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm

from psi.data.gear.schema.lerobot import DatasetStatisticalValues, LeRobotModalityMetadata

CODEBASE_VERSION = "v2.1"
TAG = "egodex_psix"
FPS = 30
ACTION_DIM = 48
CAM_EXT_DIM = 16
VIDEO_W, VIDEO_H = 480, 270
OUT_VIDEO_KEY = "observation.images.egocentric"
TRAIN_PARTS = ["part1", "part2", "part3", "part4", "part5", "extra"]
SPEED_BIN_FRAMES = 500


@dataclass
class Episode:
    index: int
    task_index: int
    part: str
    task_name: str
    stem: str
    hdf5: Path
    mp4: Path


def read_prompt(h5: h5py.File) -> str:
    a = h5.attrs
    key = "llm_description2" if a["llm_type"] == "reversible" and a["which_llm_description"] != "1" else "llm_description"
    text = a[key]
    return (text.decode("utf-8") if isinstance(text, bytes) else str(text)).strip()


def ffmpeg_bin() -> str:
    p = shutil.which("ffmpeg")
    if p:
        return p
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def transcode(src: Path, dst: Path, n_frames: int, crf: int) -> None:
    """First n_frames of src -> dst at VIDEO_W x VIDEO_H, h264/yuv420p. Errors if the video is shorter."""
    r = subprocess.run(
        [ffmpeg_bin(), "-y", "-v", "error", "-nostdin", "-progress", "pipe:1",
         "-i", str(src), "-map", "0:v:0", "-an", "-sn", "-dn",
         "-vf", f"scale={VIDEO_W}:{VIDEO_H}", "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf),
         "-threads", "1", "-pix_fmt", "yuv420p", "-vsync", "0", "-frames:v", str(n_frames), str(dst)],
        capture_output=True)
    if r.returncode != 0:
        raise RuntimeError(f"ffmpeg failed on {src}: {r.stderr.decode(errors='replace')[-500:]}")
    written = int(re.findall(rb"frame=\s*(\d+)", r.stdout)[-1])
    if written != n_frames:
        raise ValueError(f"{src}: video has {written} frames, hdf5 has {n_frames}")


def list_f32(x: np.ndarray) -> pa.Array:
    x = np.ascontiguousarray(x, dtype=np.float32)
    n, d = x.shape
    offsets = pa.array(np.arange(0, (n + 1) * d, d, dtype=np.int32))
    return pa.ListArray.from_arrays(offsets, pa.array(x.ravel(), type=pa.float32()))


def speed_from_frames(n_frames: int) -> float:
    return float(max(SPEED_BIN_FRAMES, round(n_frames / SPEED_BIN_FRAMES) * SPEED_BIN_FRAMES))


def stats_of(x: np.ndarray) -> Dict[str, Any]:
    x = np.asarray(x, dtype=np.float64).reshape(len(x), -1)
    return {"min": x.min(0).tolist(), "max": x.max(0).tolist(), "mean": x.mean(0).tolist(),
            "std": x.std(0).tolist(), "count": [int(len(x))]}


# ----------------------------------------------------------------------------- per episode

def convert_episode(ep: Episode, out: Path, chunks_size: int, crf: int) -> Dict[str, Any]:
    """Write data/ + videos/ for one episode; returns its episodes_stats.jsonl row plus length/prompt."""
    with h5py.File(ep.hdf5, "r") as f:
        prompt = read_prompt(f)
        actions = f["actions_48d"][:]
        cam = f["transforms/camera"][:]
    n = min(len(actions), len(cam))
    actions = np.asarray(actions[:n], dtype=np.float32)
    cam = np.asarray(cam[:n], dtype=np.float32).reshape(n, CAM_EXT_DIM)

    idx = np.arange(n, dtype=np.int64)
    timestamp = (idx / FPS).astype(np.float32)
    table = pa.table({
        "action": list_f32(actions),
        "camera_extrinsic": list_f32(cam),
        "timestamp": pa.array(timestamp, pa.float32()),
        "frame_index": pa.array(idx, pa.int64()),
        "episode_index": pa.array(np.full(n, ep.index, np.int64), pa.int64()),
        "index": pa.array(idx, pa.int64()),
        "task_index": pa.array(np.full(n, ep.task_index, np.int64), pa.int64()),
        "next.done": pa.array(idx == n - 1, pa.bool_()),
        "task_description": pa.array([prompt] * n, pa.string()),
        "memory_desc": pa.array([""] * n, pa.string()),
        "subtask_prompt": pa.array([""] * n, pa.string()),
        "next_subtask": pa.array([""] * n, pa.string()),
        "prev_subtask": pa.array([""] * n, pa.string()),
        "memory_items": pa.array(["[]"] * n, pa.string()),
        "sub_task_index": pa.array(np.zeros(n, np.int64), pa.int64()),
        "sub_goal_frame_index": pa.array(np.zeros(n, np.int64), pa.int64()),
        "sub_task_delta": pa.array(np.zeros(n, np.float32), pa.float32()),
        "sub_goal_image_path": pa.array([""] * n, pa.string()),
    })

    chunk = ep.index // chunks_size
    pq_out = out / "data" / f"chunk-{chunk:03d}" / f"episode_{ep.index:06d}.parquet"
    vid_out = out / "videos" / f"chunk-{chunk:03d}" / OUT_VIDEO_KEY / f"episode_{ep.index:06d}.mp4"
    pq_out.parent.mkdir(parents=True, exist_ok=True)
    vid_out.parent.mkdir(parents=True, exist_ok=True)
    transcode(ep.mp4, vid_out.with_suffix(".tmp.mp4"), n, crf)
    pq.write_table(table, pq_out)
    os.replace(vid_out.with_suffix(".tmp.mp4"), vid_out)

    return {"episode_index": ep.index, "length": n, "prompt": prompt,
            "stats": {"action": stats_of(actions), "camera_extrinsic": stats_of(cam),
                      "timestamp": stats_of(timestamp[:, None]), "sub_task_delta": stats_of(np.zeros((n, 1)))}}


def discover(data_root: Path, parts: List[str], limit: int | None) -> tuple[List[Episode], Dict[str, int]]:
    def stem_key(p: Path):
        return (0, int(p.stem)) if p.stem.isdigit() else (1, p.stem)

    episodes: List[Episode] = []
    tasks: Dict[str, int] = {}
    for part in parts:
        for task_dir in sorted(p for p in (data_root / part).iterdir() if p.is_dir()):
            for h5 in sorted(task_dir.glob("*.hdf5"), key=stem_key):
                if not h5.with_suffix(".mp4").exists():
                    continue
                task_idx = tasks.setdefault(task_dir.name, len(tasks))
                episodes.append(Episode(len(episodes), task_idx, part, task_dir.name, h5.stem, h5.resolve(), h5.with_suffix(".mp4").resolve()))
                if limit is not None and len(episodes) >= limit:
                    return episodes, tasks
    return episodes, tasks


# ----------------------------------------------------------------------------- meta

def build_modality() -> Dict[str, Any]:
    sub = {"rotation_type": None, "absolute": True, "dtype": "float32"}
    return {
        "state": {"pose": {"original_key": "action", "start": 0, "end": ACTION_DIM, **sub},
                  "camera_extrinsic": {"original_key": "camera_extrinsic", "start": 0, "end": CAM_EXT_DIM, **sub}},
        "action": {"pose": {"original_key": "action", "start": 0, "end": ACTION_DIM, **sub}},
        "video": {"egocentric": {"original_key": OUT_VIDEO_KEY}},
        "subgoal": {"egocentric": {"original_key": "sub_goal_image_path"}},
        "annotation": {
            "human_instruction": {"original_key": "task_description"},
            "memory_desc": {"original_key": "memory_desc"},
            "sub_task": {"original_key": "subtask_prompt"},
            "next_sub_task": {"original_key": "next_subtask"},
            "prev_sub_task": {"original_key": "prev_subtask"},
            "memory_items": {"original_key": "memory_items"},
            "sub_task_delta": {"original_key": "sub_task_delta"},
        },
        "meta": {k: {"original_key": k} for k in (
            "quality", "speed", "control_mode", "embodiment_tag", "failure_type", "scene_type",
            "data_source", "operator_id", "task_description", "episode_length", "number_of_tasks")},
    }


def build_info(n_eps: int, n_frames: int, n_tasks: int, chunks_size: int) -> Dict[str, Any]:
    feats: Dict[str, Any] = {
        "action": {"dtype": "float32", "shape": [ACTION_DIM]},
        "camera_extrinsic": {"dtype": "float32", "shape": [CAM_EXT_DIM]},
        "timestamp": {"dtype": "float32", "shape": [1]},
        "frame_index": {"dtype": "int64", "shape": [1]},
        "episode_index": {"dtype": "int64", "shape": [1]},
        "index": {"dtype": "int64", "shape": [1]},
        "task_index": {"dtype": "int64", "shape": [1]},
        "next.done": {"dtype": "bool", "shape": [1]},
        "task_description": {"dtype": "string", "shape": [1]},
        "memory_desc": {"dtype": "string", "shape": [1]},
        "subtask_prompt": {"dtype": "string", "shape": [1]},
        "next_subtask": {"dtype": "string", "shape": [1]},
        "prev_subtask": {"dtype": "string", "shape": [1]},
        "memory_items": {"dtype": "string", "shape": [1]},
        "sub_task_index": {"dtype": "int64", "shape": [1]},
        "sub_goal_frame_index": {"dtype": "int64", "shape": [1]},
        "sub_task_delta": {"dtype": "float32", "shape": [1]},
        "sub_goal_image_path": {"dtype": "string", "shape": [1],
                                "image_info": {"shape": [VIDEO_H, VIDEO_W, 3], "names": ["height", "width", "channel"],
                                               "encoding": "jpeg", "fps": FPS}},
        OUT_VIDEO_KEY: {"dtype": "video", "shape": [VIDEO_H, VIDEO_W, 3], "names": ["height", "width", "channel"],
                        "video_info": {"video.fps": float(FPS), "video.codec": "h264", "video.pix_fmt": "yuv420p",
                                       "video.is_depth_map": False, "has_audio": False}},
    }
    return {
        "codebase_version": CODEBASE_VERSION,
        "robot_type": "human",
        "total_episodes": n_eps,
        "total_frames": n_frames,
        "total_tasks": n_tasks,
        "total_videos": n_eps,
        "total_chunks": max(1, math.ceil(n_eps / chunks_size)),
        "chunks_size": chunks_size,
        "fps": FPS,
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
        "features": feats,
    }


def aggregate_stats(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """stats.json from the per-episode rows. Exact quantiles are not aggregatable per episode,
    so q01/q99 are the global min/max (the FAST tokenizer / pretrain normalisation use
    assets/stats/egodex_*.json, not this file; the loader only requires it to exist and validate)."""
    out: Dict[str, Any] = {}
    for key in rows[0]["stats"]:
        n = np.array([r["stats"][key]["count"][0] for r in rows], dtype=np.float64)[:, None]
        mean = np.array([r["stats"][key]["mean"] for r in rows])
        std = np.array([r["stats"][key]["std"] for r in rows])
        g_mean = (n * mean).sum(0) / n.sum()
        g_std = np.sqrt(np.maximum((n * (std ** 2 + mean ** 2)).sum(0) / n.sum() - g_mean ** 2, 0))
        g_min = np.array([r["stats"][key]["min"] for r in rows]).min(0)
        g_max = np.array([r["stats"][key]["max"] for r in rows]).max(0)
        out[key] = {"mean": g_mean.tolist(), "std": g_std.tolist(), "min": g_min.tolist(), "max": g_max.tolist(),
                    "q01": g_min.tolist(), "q99": g_max.tolist()}
    return out


# ----------------------------------------------------------------------------- main

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", type=Path, required=True, help="EgoDex root holding part1..part5/extra/test")
    ap.add_argument("--out", type=Path, required=True, help="output pack root")
    ap.add_argument("--parts", nargs="+", default=TRAIN_PARTS, help="which EgoDex parts to convert")
    ap.add_argument("--limit", type=int, default=None, help="convert only the first N episodes (smoke test)")
    ap.add_argument("--chunks-size", type=int, default=1000)
    ap.add_argument("--num-workers", type=int, default=max(1, os.cpu_count() or 1))
    ap.add_argument("--crf", type=int, default=23)
    args = ap.parse_args()

    out = args.out.expanduser().resolve()
    (out / "meta").mkdir(parents=True, exist_ok=True)
    episodes, tasks = discover(args.data_root.expanduser().resolve(), args.parts, args.limit)
    print(f"{len(episodes)} episodes / {len(tasks)} tasks -> {out}", flush=True)

    # resume: rows already in episodes_stats.jsonl whose parquet + mp4 exist are kept
    stats_path = out / "meta" / "episodes_stats.jsonl"
    rows: Dict[int, Dict[str, Any]] = {}
    if stats_path.exists():
        for line in stats_path.read_text().splitlines():
            row = json.loads(line)
            ep = episodes[row["episode_index"]]
            chunk = ep.index // args.chunks_size
            if (out / "data" / f"chunk-{chunk:03d}" / f"episode_{ep.index:06d}.parquet").exists() and \
               (out / "videos" / f"chunk-{chunk:03d}" / OUT_VIDEO_KEY / f"episode_{ep.index:06d}.mp4").exists():
                rows[ep.index] = row
    todo = [ep for ep in episodes if ep.index not in rows]
    print(f"done: {len(rows)}  todo: {len(todo)}", flush=True)

    with open(stats_path, "w", encoding="utf-8") as f_stats:
        for row in rows.values():
            f_stats.write(json.dumps(row) + "\n")
        with ProcessPoolExecutor(max_workers=args.num_workers) as ex:
            futures = [ex.submit(convert_episode, ep, out, args.chunks_size, args.crf) for ep in todo]
            for fut in tqdm(as_completed(futures), total=len(futures), desc="Converting", unit="ep"):
                row = fut.result()
                rows[row["episode_index"]] = row
                f_stats.write(json.dumps(row) + "\n")
                f_stats.flush()

    ep_rows: List[Dict[str, Any]] = []
    cursor = 0
    for ep in episodes:
        row = rows[ep.index]
        n = row["length"]
        ep_rows.append({
            "episode_index": ep.index,
            "episode_unique_id": f"{ep.part}/{ep.task_name}/{ep.stem}",
            "tasks": [ep.task_index],
            "length": n,
            "dataset_from_index": cursor,
            "dataset_to_index": cursor + n - 1,
            "task_description": row["prompt"],
            "episode_length": n,
            "number_of_tasks": 1,
            "speed": speed_from_frames(n),
            "quality": 1.0,
            "control_mode": "",
            "embodiment_tag": TAG,
            "failure_type": "",
            "scene_type": ep.task_name,
            "data_source": "egodex",
            "operator_id": "",
        })
        cursor += n

    with open(out / "meta" / "episodes.jsonl", "w", encoding="utf-8") as f:
        for row in ep_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    with open(out / "meta" / "tasks.jsonl", "w", encoding="utf-8") as f:
        for name, ti in sorted(tasks.items(), key=lambda kv: kv[1]):
            f.write(json.dumps({"task_index": ti, "task": name, "category": "", "description": ""}, ensure_ascii=False) + "\n")

    stats = aggregate_stats([rows[ep.index] for ep in episodes])
    for v in stats.values():
        DatasetStatisticalValues.model_validate(v)
    (out / "meta" / "stats.json").write_text(json.dumps(stats, indent=1))
    modality = build_modality()
    LeRobotModalityMetadata.model_validate(modality)
    (out / "meta" / "modality.json").write_text(json.dumps(modality, indent=1))
    (out / "meta" / "info.json").write_text(json.dumps(build_info(len(ep_rows), cursor, len(tasks), args.chunks_size), indent=4, ensure_ascii=False))
    print(f"\nDone: {len(ep_rows)} episodes / {cursor} frames -> {out}  tag={TAG}", flush=True)


if __name__ == "__main__":
    main()
