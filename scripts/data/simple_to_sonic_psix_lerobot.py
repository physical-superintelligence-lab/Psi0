#!/usr/bin/env python3
"""Convert a SIMPLE G1 SONIC teleop dataset into a PsiX ``psix_g1_sonic`` pack at ``--fps``.

Usage:
    PYTHONPATH=src python scripts/data/simple_to_sonic_psix_lerobot.py <simple dataset> --out <pack>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from psi.data.gear.schema.lerobot import DatasetStatisticalValues, LeRobotModalityMetadata
from raw_sonic_to_psix_lerobot import (
    DATA_SOURCE, OUT_SUBGOAL_IMAGE_KEY, OUT_VIDEO_KEY, TAG_NO_NECK, TOKEN_DIM,
    build_info, build_modality, list_f32, read_jsonl, speed_from_frames, stats_of,
)

SRC_VIDEO_KEY = "observation.images.ego_view"
TOKEN_KEY = "action.body_token_v1_1"
HAND = ["thumb_0", "thumb_1", "thumb_2", "index_0", "index_1", "middle_0", "middle_1"]
LEG_WAIST, ARM_L, ARM_R, HAND_L, HAND_R = slice(0, 15), slice(15, 22), slice(22, 29), slice(29, 36), slice(36, 43)
TOKEN, ACT_HANDS = slice(0, TOKEN_DIM), slice(TOKEN_DIM, TOKEN_DIM + 14)


def check_layout(info: Dict[str, Any]) -> None:
    s = info["features"]["observation.state"]["names"]
    a = info["features"]["action"]["names"]
    for side, sl, asl in (("left", HAND_L, slice(64, 71)), ("right", HAND_R, slice(71, 78))):
        want = [f"{side}_hand_{j}_joint" for j in HAND]
        assert s[sl] == want and a[asl] == want, f"{side} hand names differ from {want}"
    assert s[ARM_L.start] == "left_shoulder_pitch_joint" and s[ARM_R.start] == "right_shoulder_pitch_joint"
    assert s[0] == "left_hip_pitch_joint" and s[6] == "right_hip_pitch_joint" and s[12] == "waist_yaw_joint"


def resample_index(n: int, src_fps: float, fps: float) -> np.ndarray:
    k = np.arange(int(np.floor((n - 1) * fps / src_fps + 1e-9)) + 1)
    return np.minimum(np.rint(k * src_fps / fps).astype(np.int64), n - 1)


def write_video(src: Path, dst: Path, keep: np.ndarray, n_src: int, fps: int) -> None:
    keep_set, k = set(keep.tolist()), 0
    dst.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(src)) as fin, av.open(str(dst), "w") as fout:
        s_in = fin.streams.video[0]
        s_out = fout.add_stream("libx264", rate=fps)
        s_out.width, s_out.height, s_out.pix_fmt = s_in.width, s_in.height, "yuv420p"
        s_out.options = {"crf": "18"}
        written = 0
        for frame in fin.decode(s_in):
            if k in keep_set:
                fout.mux(s_out.encode(av.VideoFrame.from_ndarray(frame.to_ndarray(format="rgb24"), format="rgb24")))
                written += 1
            k += 1
        fout.mux(s_out.encode())
    assert k == n_src and written == len(keep), f"{src}: {k} frames (parquet {n_src}), wrote {written}/{len(keep)}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", type=Path, help="SIMPLE dataset root (meta/ data/ videos/)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--chunks-size", type=int, default=1000)
    args = ap.parse_args()

    src, out = args.src.expanduser().resolve(), args.out.expanduser().resolve()
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} exists and is not empty")
    info = json.loads((src / "meta" / "info.json").read_text())
    check_layout(info)
    src_fps = float(info["fps"])
    h, w, _ = info["features"][SRC_VIDEO_KEY]["shape"]
    src_tasks = {int(t["task_index"]): str(t["task"]) for t in read_jsonl(src / "meta" / "tasks.jsonl")}
    discarded = set(int(i) for i in info.get("discarded_episode_indices", []))
    for d in ("data", "videos", "meta"):
        (out / d).mkdir(parents=True, exist_ok=True)
    (out / "images" / OUT_SUBGOAL_IMAGE_KEY).mkdir(parents=True)
    print(f"=== {src} ({src_fps:g} fps) -> {out} ({args.fps} fps)  tag={TAG_NO_NECK}  video={h}x{w}", flush=True)

    tasks: Dict[str, int] = {}
    ep_rows: List[Dict[str, Any]] = []
    all_arrays: Dict[str, List[np.ndarray]] = {}
    cursor = 0
    f_stats = open(out / "meta" / "episodes_stats.jsonl", "w", encoding="utf-8")
    for ep in sorted(read_jsonl(src / "meta" / "episodes.jsonl"), key=lambda e: int(e["episode_index"])):
        src_idx = int(ep["episode_index"])
        if src_idx in discarded:
            continue
        chunk = src_idx // int(info["chunks_size"])
        df = pq.read_table(src / info["data_path"].format(episode_chunk=chunk, episode_index=src_idx)).to_pandas()
        n_src = len(df)
        keep = resample_index(n_src, src_fps, args.fps)
        state = np.stack(df["observation.state"].to_numpy()).astype(np.float32)[keep]
        action = np.stack(df["action"].to_numpy()).astype(np.float32)[keep]
        task_text = src_tasks[int(df["task_index"].iloc[0])]
        task_idx = tasks.setdefault(task_text, len(tasks))
        out_idx, n = len(ep_rows), len(keep)

        arrays = {
            "observation.state": np.concatenate(
                [state[:, HAND_L], state[:, HAND_R], state[:, ARM_L], state[:, ARM_R], state[:, LEG_WAIST]], axis=1),
            "action.hand_joints": action[:, ACT_HANDS],
            TOKEN_KEY: action[:, TOKEN],
        }
        idx = np.arange(n, dtype=np.int64)
        last = n - 1
        timestamp = (idx / float(args.fps)).astype(np.float32)
        sub_task_delta = ((last - idx) / float(args.fps)).astype(np.float32)
        cols: Dict[str, pa.Array] = {k: list_f32(v) for k, v in arrays.items()}
        cols.update({
            "timestamp": pa.array(timestamp, pa.float32()),
            "frame_index": pa.array(idx, pa.int64()),
            "episode_index": pa.array(np.full(n, out_idx, np.int64), pa.int64()),
            "index": pa.array(idx, pa.int64()),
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
        out_chunk = out_idx // args.chunks_size
        pq_out = out / "data" / f"chunk-{out_chunk:03d}" / f"episode_{out_idx:06d}.parquet"
        pq_out.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.table(cols), pq_out)
        write_video(src / info["video_path"].format(episode_chunk=chunk, episode_index=src_idx, video_key=SRC_VIDEO_KEY),
                    out / "videos" / f"chunk-{out_chunk:03d}" / OUT_VIDEO_KEY / f"episode_{out_idx:06d}.mp4",
                    keep, n_src, args.fps)

        arrays["timestamp"] = timestamp[:, None]
        arrays["sub_task_delta"] = sub_task_delta[:, None]
        for k, v in arrays.items():
            all_arrays.setdefault(k, []).append(v)
        f_stats.write(json.dumps({"episode_index": out_idx, "stats": {k: stats_of(v, False) for k, v in arrays.items()}}) + "\n")
        env = json.loads(ep["environment_config"]) if "environment_config" in ep else {}
        ep_rows.append({
            "episode_index": out_idx,
            "episode_unique_id": f"{src.name}/episode_{src_idx:06d}",
            "tasks": [task_idx],
            "length": n,
            "dataset_from_index": cursor,
            "dataset_to_index": cursor + n - 1,
            "task_description": task_text,
            "episode_length": n,
            "number_of_tasks": 1,
            "speed": speed_from_frames(n, args.fps),
            "quality": 1.0,
            "control_mode": "",
            "embodiment_tag": TAG_NO_NECK,
            "failure_type": "",
            "scene_type": env.get("uid", src.name),
            "data_source": DATA_SOURCE,
            "operator_id": "",
        })
        cursor += n
        print(f"  ep {out_idx:4d} <- episode_{src_idx:06d}  frames {n_src} -> {n}", flush=True)
    f_stats.close()

    with open(out / "meta" / "episodes.jsonl", "w", encoding="utf-8") as f:
        for row in ep_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    with open(out / "meta" / "tasks.jsonl", "w", encoding="utf-8") as f:
        for text, ti in sorted(tasks.items(), key=lambda kv: kv[1]):
            f.write(json.dumps({"task_index": ti, "task": text, "category": "", "description": text}, ensure_ascii=False) + "\n")
    stats = {k: stats_of(np.concatenate(v, 0), True) for k, v in all_arrays.items()}
    for v in stats.values():
        DatasetStatisticalValues.model_validate(v)
    (out / "meta" / "stats.json").write_text(json.dumps(stats, indent=1))
    modality = build_modality(False, TOKEN_KEY)
    LeRobotModalityMetadata.model_validate(modality)
    (out / "meta" / "modality.json").write_text(json.dumps(modality, indent=1))
    info_out = build_info(False, TOKEN_KEY, len(ep_rows), cursor, len(tasks), args.chunks_size, args.fps, (h, w))
    (out / "meta" / "info.json").write_text(json.dumps(info_out, indent=4, ensure_ascii=False))
    print(f"\nDone: {len(ep_rows)} episodes / {cursor} frames -> {out}", flush=True)


if __name__ == "__main__":
    main()
