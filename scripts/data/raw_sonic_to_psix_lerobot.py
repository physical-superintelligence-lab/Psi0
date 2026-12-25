#!/usr/bin/env python3
"""Convert gear_sonic ``run_data_exporter.py`` recordings into a PsiX ``lerobot_humanoid`` pack.

Source = one recording session as written by the exporter (LeRobot v2.1, GR00T-WBC schema,
see ``recording_format.md`` next to it), given as a directory or a .tar.gz:

    <rec>/meta/{info.json, episodes.jsonl, tasks.jsonl, ...}
    <rec>/data/chunk-XXX/episode_XXXXXX.parquet
        observation.state[43]        measured joints, URDF group order (SRC_* slices below)
        action.wbc[43]               last WBC joint target, same layout (hand part = last hand command)
        action.motion_token[64]      sonic encoder token; encoder named by info.json script_config.encoder_file
        observation.neck_state[2]    [yaw, pitch] rad            (only when recorded with a neck)
        action.neck[2]               [yaw, pitch] rad command    (only when recorded with a neck)
    <rec>/videos/chunk-XXX/observation.images.ego_view/episode_XXXXXX.mp4

Target = the psix finetune pack layout (tag psix_g1_sonic_neck with a neck, psix_g1_sonic without):

    observation.state         45D [hand(14) | arm(14) | leg(15) | neck(2)]   or 43D without the neck
    action.hand_joints        14D hand command, Dex3 command order (L7 | R7)
    action.body_token_v1_1    64D = action.motion_token   (action.body_token when encoder_file is sonic_v1)
    action.neck               2D  neck command (neck packs only)
    task_description + blank subtask / sub-goal columns (loader falls back to future-frame goals)
    videos/chunk-XXX/observation.images.egocentric/episode_XXXXXX.mp4   (copied byte-for-byte)
    meta/{info.json, modality.json, episodes.jsonl, tasks.jsonl, episodes_stats.jsonl, stats.json}

Hand joints: the source hand blocks are in URDF order [index_0 index_1 middle_0 middle_1 thumb_0 thumb_1
thumb_2]; the pack keeps the Dex3 command order [thumb_0 thumb_1 thumb_2 index_0 index_1 middle_0
middle_1] (HAND_URDF_TO_COMMAND), the same order the exporter's teleop.*_hand_joints use.

Usage:
    PYTHONPATH=src python scripts/data/raw_sonic_to_psix_lerobot.py \\
        /data/2026-10-13-17-51-30 /data/2026-10-14-09-00-00.tar.gz \\
        --out .data/lerobot_humanoid/pick_bottle/g1 \\
        --prompt "Pick the bottle and place it on the cart"
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import tarfile
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from psi.data.gear.schema.lerobot import DatasetStatisticalValues, LeRobotModalityMetadata

CODEBASE_VERSION = "v2.1"
ROBOT_TYPE = "g1"
TAG_NECK = "psix_g1_sonic_neck"
TAG_NO_NECK = "psix_g1_sonic"
DATA_SOURCE = "teleop"

SRC_VIDEO_KEY = "observation.images.ego_view"
SRC_STATE = "observation.state"
SRC_ACTION_WBC = "action.wbc"
SRC_TOKEN = "action.motion_token"
SRC_NECK_STATE = "observation.neck_state"
SRC_NECK_ACTION = "action.neck"

OUT_VIDEO_KEY = "observation.images.egocentric"
OUT_SUBGOAL_IMAGE_KEY = "observation.images.subgoal"

TOKEN_DIM = 64
NECK_DIM = 2
SPEED_BIN_FRAMES = 500

# Source 43D layout (observation.state / action.wbc), URDF group order.
SRC_LEG_WAIST = slice(0, 15)      # L leg(6) | R leg(6) | waist(3)
SRC_ARM_L = slice(15, 22)
SRC_HAND_L = slice(22, 29)
SRC_ARM_R = slice(29, 36)
SRC_HAND_R = slice(36, 43)
# URDF hand block [index_0 index_1 middle_0 middle_1 thumb_0 thumb_1 thumb_2]
#   -> command    [thumb_0 thumb_1 thumb_2 index_0 index_1 middle_0 middle_1]
HAND_URDF_TO_COMMAND = [4, 5, 6, 0, 1, 2, 3]


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def col2d(df: pd.DataFrame, name: str) -> np.ndarray:
    return np.stack(df[name].to_numpy()).astype(np.float32)


def list_f32(x: np.ndarray) -> pa.Array:
    """(N,D) float array -> pyarrow list<float32> column (what the existing packs use)."""
    x = np.ascontiguousarray(x, dtype=np.float32)
    n, d = x.shape
    offsets = pa.array(np.arange(0, (n + 1) * d, d, dtype=np.int32))
    return pa.ListArray.from_arrays(offsets, pa.array(x.ravel(), type=pa.float32()))


def speed_from_frames(n_frames: int, fps: int) -> float:
    binf = float(SPEED_BIN_FRAMES) * float(fps) / 30.0
    return float(max(SPEED_BIN_FRAMES, round(n_frames / binf) * SPEED_BIN_FRAMES))


def stats_of(x: np.ndarray, with_quantiles: bool) -> Dict[str, Any]:
    x = np.asarray(x, dtype=np.float64).reshape(len(x), -1)
    out = {"min": x.min(0).tolist(), "max": x.max(0).tolist(), "mean": x.mean(0).tolist(), "std": x.std(0).tolist()}
    if with_quantiles:
        out["q01"] = np.quantile(x, 0.01, axis=0).tolist()
        out["q99"] = np.quantile(x, 0.99, axis=0).tolist()
    else:
        out["count"] = [int(len(x))]
    return out


# ----------------------------------------------------------------------------- source recordings

@dataclass
class Recording:
    name: str
    root: Path
    info: Dict[str, Any]
    episodes: List[Dict[str, Any]]
    tasks: Dict[int, str]

    @property
    def fps(self) -> int:
        return int(self.info["fps"])

    @property
    def has_neck(self) -> bool:
        return SRC_NECK_STATE in self.info["features"] and SRC_NECK_ACTION in self.info["features"]

    @property
    def token_key(self) -> str:
        """Token column named after the encoder that produced it: sonic_v1_1 -> body_token_v1_1, else body_token."""
        enc = str(self.info["script_config"]["encoder_file"])
        return "action.body_token_v1_1" if "v1_1" in enc else "action.body_token"

    @property
    def video_hw(self) -> Tuple[int, int]:
        h, w, _ = self.info["features"][SRC_VIDEO_KEY]["shape"]
        return int(h), int(w)

    @property
    def discarded(self) -> set:
        return set(int(i) for i in self.info.get("discarded_episode_indices", []))

    def parquet(self, ep_idx: int) -> Path:
        return self.root / self.info["data_path"].format(
            episode_chunk=ep_idx // int(self.info["chunks_size"]), episode_index=ep_idx)

    def video(self, ep_idx: int) -> Path:
        return self.root / self.info["video_path"].format(
            episode_chunk=ep_idx // int(self.info["chunks_size"]), episode_index=ep_idx, video_key=SRC_VIDEO_KEY)


def load_recording(src: Path, scratch: Path) -> Recording:
    """src = recording dir, a dir holding one recording, or a .tar.gz of either."""
    if not src.is_dir():
        dst = scratch / src.name.split(".")[0]
        print(f"[extract] {src} -> {dst}", flush=True)
        with tarfile.open(src) as tf:
            tf.extractall(dst, filter="data")
        src = dst
    if (src / "meta" / "info.json").is_file():
        root = src
    else:
        root = next(p for p in sorted(src.iterdir()) if (p / "meta" / "info.json").is_file())
    info = json.loads((root / "meta" / "info.json").read_text())
    episodes = read_jsonl(root / "meta" / "episodes.jsonl")
    tasks = {int(t["task_index"]): str(t["task"]) for t in read_jsonl(root / "meta" / "tasks.jsonl")}
    return Recording(name=root.name, root=root, info=info, episodes=episodes, tasks=tasks)


# ----------------------------------------------------------------------------- conversion

def hands(x: np.ndarray) -> np.ndarray:
    return np.concatenate([x[:, SRC_HAND_L][:, HAND_URDF_TO_COMMAND], x[:, SRC_HAND_R][:, HAND_URDF_TO_COMMAND]], axis=1)


def convert_episode(rec: Recording, src_idx: int, out_idx: int, task_idx: int, task_text: str,
                    out_root: Path, chunks_size: int) -> Dict[str, np.ndarray]:
    """Write data/ + videos/ for one episode; returns the float arrays for stats."""
    df = pq.read_table(rec.parquet(src_idx)).to_pandas()
    n = len(df)
    fps = rec.fps

    src_state = col2d(df, SRC_STATE)
    src_wbc = col2d(df, SRC_ACTION_WBC)
    parts = [hands(src_state), src_state[:, SRC_ARM_L], src_state[:, SRC_ARM_R], src_state[:, SRC_LEG_WAIST]]
    if rec.has_neck:
        parts.append(col2d(df, SRC_NECK_STATE))
    arrays: Dict[str, np.ndarray] = {
        "observation.state": np.concatenate(parts, axis=1),
        "action.hand_joints": hands(src_wbc),
        rec.token_key: col2d(df, SRC_TOKEN),
    }
    if rec.has_neck:
        arrays["action.neck"] = col2d(df, SRC_NECK_ACTION)

    idx = np.arange(n, dtype=np.int64)
    last = n - 1
    timestamp = (idx / float(fps)).astype(np.float32)
    sub_task_delta = ((last - idx) / float(fps)).astype(np.float32)   # one segment whose goal is the final frame
    cols: Dict[str, pa.Array] = {k: list_f32(v) for k, v in arrays.items()}
    cols.update({
        "timestamp": pa.array(timestamp, pa.float32()),
        "frame_index": pa.array(idx, pa.int64()),
        "episode_index": pa.array(np.full(n, out_idx, np.int64), pa.int64()),
        "index": pa.array(idx, pa.int64()),                      # per-episode index, as in the existing packs
        "task_index": pa.array(np.full(n, task_idx, np.int64), pa.int64()),
        "task_description": pa.array([task_text] * n, pa.string()),
        "next.done": pa.array(idx == last, pa.bool_()),
        "memory_desc": pa.array([""] * n, pa.string()),
        "subtask_prompt": pa.array([""] * n, pa.string()),
        "next_subtask": pa.array([""] * n, pa.string()),
        "prev_subtask": pa.array([""] * n, pa.string()),
        "memory_items": pa.array(["[]"] * n, pa.string()),
        "sub_task_index": pa.array(np.zeros(n, np.int64), pa.int64()),
        "sub_goal_frame_index": pa.array(np.full(n, last, np.int64), pa.int64()),
        "sub_task_delta": pa.array(sub_task_delta, pa.float32()),
        "sub_goal_image_path": pa.array([""] * n, pa.string()),
    })

    chunk = out_idx // chunks_size
    pq_out = out_root / "data" / f"chunk-{chunk:03d}" / f"episode_{out_idx:06d}.parquet"
    vid_out = out_root / "videos" / f"chunk-{chunk:03d}" / OUT_VIDEO_KEY / f"episode_{out_idx:06d}.mp4"
    pq_out.parent.mkdir(parents=True, exist_ok=True)
    vid_out.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table(cols), pq_out)
    shutil.copyfile(rec.video(src_idx), vid_out)

    arrays["timestamp"] = timestamp[:, None]
    arrays["sub_task_delta"] = sub_task_delta[:, None]
    return arrays


def build_modality(has_neck: bool, token_key: str) -> Dict[str, Any]:
    sub = {"rotation_type": "euler_angles_rpy", "absolute": True, "dtype": "float32"}
    action = {
        "hand_joints": {"original_key": "action.hand_joints", "start": 0, "end": 14, **sub},
        token_key.split("action.", 1)[1]: {"original_key": token_key, "start": 0, "end": TOKEN_DIM,
                                           "rotation_type": None, "absolute": True, "dtype": "float32"},
    }
    if has_neck:
        action["neck"] = {"original_key": "action.neck", "start": 0, "end": NECK_DIM,
                          "rotation_type": None, "absolute": True, "dtype": "float32"}
    return {
        "state": {"joint_positions": {"original_key": "observation.state", "start": 0, "end": 45 if has_neck else 43, **sub}},
        "action": action,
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


def build_info(has_neck: bool, token_key: str, n_eps: int, n_frames: int, n_tasks: int, chunks_size: int,
               fps: int, video_hw: Tuple[int, int]) -> Dict[str, Any]:
    h, w = video_hw
    feats: Dict[str, Any] = {
        "observation.state": {"dtype": "float32", "shape": [45 if has_neck else 43]},
        "action.hand_joints": {"dtype": "float32", "shape": [14]},
        token_key: {"dtype": "float32", "shape": [TOKEN_DIM]},
    }
    if has_neck:
        feats["action.neck"] = {"dtype": "float32", "shape": [NECK_DIM]}
    feats.update({
        "timestamp": {"dtype": "float32", "shape": [1]},
        "frame_index": {"dtype": "int64", "shape": [1]},
        "episode_index": {"dtype": "int64", "shape": [1]},
        "index": {"dtype": "int64", "shape": [1]},
        "task_index": {"dtype": "int64", "shape": [1]},
        "task_description": {"dtype": "string", "shape": [1]},
        "next.done": {"dtype": "bool", "shape": [1]},
        "memory_desc": {"dtype": "string", "shape": [1]},
        "subtask_prompt": {"dtype": "string", "shape": [1]},
        "next_subtask": {"dtype": "string", "shape": [1]},
        "prev_subtask": {"dtype": "string", "shape": [1]},
        "memory_items": {"dtype": "string", "shape": [1]},
        "sub_task_index": {"dtype": "int64", "shape": [1]},
        "sub_goal_frame_index": {"dtype": "int64", "shape": [1]},
        "sub_task_delta": {"dtype": "float32", "shape": [1]},
        "sub_goal_image_path": {"dtype": "string", "shape": [1],
                                "image_info": {"shape": [h, w, 3], "names": ["height", "width", "channel"],
                                               "encoding": "jpeg", "fps": fps}},
        OUT_VIDEO_KEY: {"dtype": "video", "shape": [h, w, 3], "names": ["height", "width", "channel"],
                        "video_info": {"video.fps": float(fps), "video.codec": "h264", "video.pix_fmt": "yuv420p",
                                       "video.is_depth_map": False, "has_audio": False}},
    })
    return {
        "codebase_version": CODEBASE_VERSION,
        "robot_type": ROBOT_TYPE,
        "total_episodes": n_eps,
        "total_frames": n_frames,
        "total_tasks": n_tasks,
        "total_videos": n_eps,
        "total_chunks": max(1, math.ceil(n_eps / chunks_size)),
        "chunks_size": chunks_size,
        "fps": fps,
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
        "features": feats,
    }


# ----------------------------------------------------------------------------- main

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sources", nargs="+", type=Path, help="recording dirs and/or .tar.gz archives (gear_sonic exporter output)")
    ap.add_argument("--out", type=Path, required=True, help="output pack root (gets data/ videos/ images/ meta/)")
    ap.add_argument("--prompt", type=str, default=None, help="task prompt for every episode (default: the recording's tasks.jsonl)")
    ap.add_argument("--chunks-size", type=int, default=1000)
    args = ap.parse_args()

    out = args.out.expanduser().resolve()
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} exists and is not empty")
    for d in ("data", "videos", "images", "meta"):
        (out / d).mkdir(parents=True, exist_ok=True)
    (out / "images" / OUT_SUBGOAL_IMAGE_KEY).mkdir(exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="sonic_rec_") as scratch:
        recs = [load_recording(s.expanduser().resolve(), Path(scratch)) for s in args.sources]

        # one neck layout / token column / fps per pack -- all taken from the recordings' info.json
        has_neck, token_key, fps, hw = recs[0].has_neck, recs[0].token_key, recs[0].fps, recs[0].video_hw
        for r in recs[1:]:
            if (r.has_neck, r.token_key, r.fps) != (has_neck, token_key, fps):
                raise ValueError(f"{r.name}: neck/token/fps {(r.has_neck, r.token_key, r.fps)} differ from "
                                 f"{recs[0].name} {(has_neck, token_key, fps)}; convert them into separate packs")
        tag = TAG_NECK if has_neck else TAG_NO_NECK
        print(f"=== {len(recs)} recording(s) -> {out}  tag={tag}  state={'45D' if has_neck else '43D'}  token={token_key}", flush=True)

        tasks: Dict[str, int] = {}      # prompt -> task_index
        ep_rows: List[Dict[str, Any]] = []
        all_arrays: Dict[str, List[np.ndarray]] = {}
        cursor = 0
        with open(out / "meta" / "episodes_stats.jsonl", "w", encoding="utf-8") as f_stats:
            for rec in recs:
                for ep in sorted(rec.episodes, key=lambda e: int(e["episode_index"])):
                    src_idx = int(ep["episode_index"])
                    if src_idx in rec.discarded:
                        print(f"[skip] {rec.name}/episode_{src_idx:06d}: discarded by the recorder", flush=True)
                        continue
                    src_task = ep["tasks"][0]
                    prompt = args.prompt or (rec.tasks[int(src_task)] if isinstance(src_task, int) else str(src_task))
                    task_idx = tasks.setdefault(prompt, len(tasks))
                    out_idx = len(ep_rows)

                    arrays = convert_episode(rec, src_idx, out_idx, task_idx, prompt, out, args.chunks_size)
                    n = len(arrays["timestamp"])
                    for k, v in arrays.items():
                        all_arrays.setdefault(k, []).append(v)
                    f_stats.write(json.dumps({"episode_index": out_idx, "stats": {k: stats_of(v, False) for k, v in arrays.items()}}) + "\n")
                    ep_rows.append({
                        "episode_index": out_idx,
                        "episode_unique_id": f"{rec.name}/episode_{src_idx:06d}",
                        "tasks": [task_idx],
                        "length": n,
                        "dataset_from_index": cursor,
                        "dataset_to_index": cursor + n - 1,      # inclusive, as in the existing packs
                        "task_description": prompt,
                        "episode_length": n,
                        "number_of_tasks": 1,
                        "speed": speed_from_frames(n, fps),
                        "quality": 1.0,
                        "control_mode": "",
                        "embodiment_tag": tag,
                        "failure_type": "",
                        "scene_type": rec.name,
                        "data_source": DATA_SOURCE,
                        "operator_id": "",
                    })
                    cursor += n
                    print(f"  ep {out_idx:4d} <- {rec.name}/episode_{src_idx:06d}  frames={n}", flush=True)

    with open(out / "meta" / "episodes.jsonl", "w", encoding="utf-8") as f:
        for row in ep_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    with open(out / "meta" / "tasks.jsonl", "w", encoding="utf-8") as f:
        for prompt, ti in sorted(tasks.items(), key=lambda kv: kv[1]):
            f.write(json.dumps({"task_index": ti, "task": prompt, "category": "", "description": prompt}, ensure_ascii=False) + "\n")

    stats = {k: stats_of(np.concatenate(v, 0), True) for k, v in all_arrays.items()}
    for v in stats.values():
        DatasetStatisticalValues.model_validate(v)
    (out / "meta" / "stats.json").write_text(json.dumps(stats, indent=1))
    modality = build_modality(has_neck, token_key)
    LeRobotModalityMetadata.model_validate(modality)
    (out / "meta" / "modality.json").write_text(json.dumps(modality, indent=1))
    info = build_info(has_neck, token_key, len(ep_rows), cursor, len(tasks), args.chunks_size, fps, hw)
    (out / "meta" / "info.json").write_text(json.dumps(info, indent=4, ensure_ascii=False))
    print(f"\nDone: {len(ep_rows)} episodes / {cursor} frames -> {out}  tag={tag}  video={hw[0]}x{hw[1]}", flush=True)


if __name__ == "__main__":
    main()
