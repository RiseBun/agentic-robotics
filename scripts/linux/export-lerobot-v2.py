#!/usr/bin/env python3
"""Export curated HDF5 embodied demonstrations into standard Hugging Face LeRobot v2.1 format.

Produces:
  <out>/
    meta/info.json
    meta/tasks.jsonl
    meta/episodes.jsonl
    meta/episodes_stats.jsonl
    data/chunk-000/episode_000000.parquet ...
    videos/chunk-000/observation.images.agentview/episode_000000.mp4 ...
    videos/chunk-000/observation.images.wrist/episode_000000.mp4 ...

Includes built-in strict schema & frame-count validation (`--validate`).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import cv2
import h5py
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


def _write_mp4(frames_rgb: np.ndarray, out_mp4: Path, fps: int = 20) -> None:
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    h, w = int(frames_rgb.shape[1]), int(frames_rgb.shape[2])
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_mp4), fourcc, float(fps), (w, h))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open cv2 VideoWriter for {out_mp4}")
    try:
        for frame in frames_rgb:
            writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    finally:
        writer.release()


def _feature_stats(arr: np.ndarray) -> dict[str, Any]:
    a = np.asarray(arr, dtype=np.float64)
    return {
        "min": a.min(axis=0).tolist(),
        "max": a.max(axis=0).tolist(),
        "mean": a.mean(axis=0).tolist(),
        "std": a.std(axis=0).tolist(),
        "count": [int(len(a))],
    }


def export_h5_to_lerobot_v2(
    h5_path: str | Path,
    out_dir: str | Path,
    *,
    fps: int = 20,
    robot_type: str = "franka_panda",
    chunk_size: int = 1000,
    repo_id: str | None = None,
) -> dict[str, Any]:
    h5_path = Path(h5_path).resolve()
    out_dir = Path(out_dir).resolve()
    meta_dir = out_dir / "meta"
    meta_dir.mkdir(parents=True, exist_ok=True)

    tasks_map: dict[str, int] = {}
    episodes_meta: list[dict[str, Any]] = []
    episodes_stats: list[dict[str, Any]] = []
    global_idx = 0
    img_h, img_w = 128, 128

    with h5py.File(h5_path, "r") as hf:
        demo_keys = sorted(hf["data"].keys(), key=lambda s: int(s.split("_")[-1]) if s.split("_")[-1].isdigit() else s)
        for ep_idx, dk in enumerate(demo_keys):
            g = hf["data"][dk]
            ov = g["obs/agentview_rgb"][:]
            wr = g["obs/wrist_rgb"][:]
            qpos = g["obs/qpos"][:].astype(np.float32)
            grip = g["obs/gripper_pos"][:].astype(np.float32)
            if grip.ndim == 1:
                grip = grip[:, None]
            tcp_xyz = g["obs/tcp_xyz"][:].astype(np.float32)
            if "tcp_wxyz" in g["obs"]:
                tcp_wxyz = g["obs/tcp_wxyz"][:].astype(np.float32)
            else:
                tcp_wxyz = np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (len(qpos), 1))
            actions = g["actions"][:].astype(np.float32)
            if "action_delta_eef" in g:
                delta_eef = g["action_delta_eef"][:].astype(np.float32)
            else:
                dxyz = g["delta_eef_xyz"][:].astype(np.float32)
                delta_eef = np.concatenate([dxyz, np.zeros((len(dxyz), 3), dtype=np.float32), actions[:, 7:8]], axis=1)

            n = len(actions)
            img_h, img_w = int(ov.shape[1]), int(ov.shape[2])
            state = np.concatenate([qpos, grip], axis=1).astype(np.float32)
            eef_pose = np.concatenate([tcp_xyz, tcp_wxyz], axis=1).astype(np.float32)

            task_str = str(g.attrs.get("task_language", g.attrs.get("scene_name", "manipulation")))
            if task_str not in tasks_map:
                tasks_map[task_str] = len(tasks_map)
            task_idx = tasks_map[task_str]

            chunk_idx = ep_idx // chunk_size
            chunk_name = f"chunk-{chunk_idx:03d}"

            # 1. Write Parquet episode file
            pq_path = out_dir / "data" / chunk_name / f"episode_{ep_idx:06d}.parquet"
            pq_path.parent.mkdir(parents=True, exist_ok=True)
            frame_indices = np.arange(n, dtype=np.int64)
            global_indices = np.arange(global_idx, global_idx + n, dtype=np.int64)
            timestamps = (frame_indices / float(fps)).astype(np.float32)
            dones = np.zeros(n, dtype=bool)
            dones[-1] = True

            table = pa.table({
                "observation.state": pa.array(state.tolist(), type=pa.list_(pa.float32(), state.shape[1])),
                "observation.eef_pose": pa.array(eef_pose.tolist(), type=pa.list_(pa.float32(), eef_pose.shape[1])),
                "action": pa.array(actions.tolist(), type=pa.list_(pa.float32(), actions.shape[1])),
                "action.delta_eef": pa.array(delta_eef.tolist(), type=pa.list_(pa.float32(), delta_eef.shape[1])),
                "episode_index": pa.array(np.full(n, ep_idx, dtype=np.int64)),
                "frame_index": pa.array(frame_indices),
                "timestamp": pa.array(timestamps),
                "next.done": pa.array(dones),
                "task_index": pa.array(np.full(n, task_idx, dtype=np.int64)),
                "index": pa.array(global_indices),
            })
            pq.write_table(table, pq_path)

            # 2. Write MP4 videos for both cameras
            _write_mp4(ov, out_dir / "videos" / chunk_name / "observation.images.agentview" / f"episode_{ep_idx:06d}.mp4", fps=fps)
            _write_mp4(wr, out_dir / "videos" / chunk_name / "observation.images.wrist" / f"episode_{ep_idx:06d}.mp4", fps=fps)

            episodes_meta.append({
                "episode_index": ep_idx,
                "tasks": [task_str],
                "length": n,
                "target": str(g.attrs.get("target", "")),
                "destination": str(g.attrs.get("destination", "")),
                "success": bool(g.attrs.get("success", True)),
                "has_recovery": bool(g.attrs.get("has_recovery", False)),
                "dr_enabled": bool(g.attrs.get("dr_enabled", False)),
                "table_height": float(g.attrs.get("table_height", 0.80)),
            })
            episodes_stats.append({
                "episode_index": ep_idx,
                "stats": {
                    "observation.state": _feature_stats(state),
                    "observation.eef_pose": _feature_stats(eef_pose),
                    "action": _feature_stats(actions),
                    "action.delta_eef": _feature_stats(delta_eef),
                },
            })
            global_idx += n

    total_eps = len(episodes_meta)
    total_chunks = max(1, (total_eps + chunk_size - 1) // chunk_size)

    # 3. Write meta/tasks.jsonl, meta/episodes.jsonl, meta/episodes_stats.jsonl, meta/info.json
    with (meta_dir / "tasks.jsonl").open("w", encoding="utf-8") as f:
        for task_str, tidx in sorted(tasks_map.items(), key=lambda kv: kv[1]):
            f.write(json.dumps({"task_index": tidx, "task": task_str}) + "\n")

    with (meta_dir / "episodes.jsonl").open("w", encoding="utf-8") as f:
        for row in episodes_meta:
            f.write(json.dumps(row) + "\n")

    with (meta_dir / "episodes_stats.jsonl").open("w", encoding="utf-8") as f:
        for row in episodes_stats:
            f.write(json.dumps(row) + "\n")

    info = {
        "codebase_version": "v2.1",
        "robot_type": robot_type,
        "total_episodes": total_eps,
        "total_frames": global_idx,
        "total_tasks": len(tasks_map),
        "total_videos": total_eps * 2,
        "total_chunks": total_chunks,
        "chunks_size": chunk_size,
        "fps": fps,
        "splits": {"train": f"0:{total_eps}"},
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
        "features": {
            "observation.images.agentview": {
                "dtype": "video",
                "shape": [img_h, img_w, 3],
                "names": ["height", "width", "channel"],
                "video_info": {"video.fps": float(fps), "video.codec": "mp4v", "video.pix_fmt": "yuv420p"},
            },
            "observation.images.wrist": {
                "dtype": "video",
                "shape": [img_h, img_w, 3],
                "names": ["height", "width", "channel"],
                "video_info": {"video.fps": float(fps), "video.codec": "mp4v", "video.pix_fmt": "yuv420p"},
            },
            "observation.state": {
                "dtype": "float32",
                "shape": [8],
                "names": ["joint_0", "joint_1", "joint_2", "joint_3", "joint_4", "joint_5", "joint_6", "gripper"],
            },
            "observation.eef_pose": {
                "dtype": "float32",
                "shape": [7],
                "names": ["x", "y", "z", "qw", "qx", "qy", "qz"],
            },
            "action": {
                "dtype": "float32",
                "shape": [8],
                "names": ["joint_0", "joint_1", "joint_2", "joint_3", "joint_4", "joint_5", "joint_6", "gripper"],
            },
            "action.delta_eef": {
                "dtype": "float32",
                "shape": [7],
                "names": ["dx", "dy", "dz", "rx", "ry", "rz", "gripper"],
            },
            "episode_index": {"dtype": "int64", "shape": [1], "names": None},
            "frame_index": {"dtype": "int64", "shape": [1], "names": None},
            "timestamp": {"dtype": "float32", "shape": [1], "names": None},
            "next.done": {"dtype": "bool", "shape": [1], "names": None},
            "task_index": {"dtype": "int64", "shape": [1], "names": None},
            "index": {"dtype": "int64", "shape": [1], "names": None},
        },
    }
    if repo_id:
        info["repo_id"] = repo_id
    (meta_dir / "info.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    return info


def validate_lerobot_v2(dataset_dir: str | Path) -> dict[str, Any]:
    """Read back every Parquet file, MP4 video, and meta file to assert strict LeRobot v2.1 compliance."""
    root = Path(dataset_dir).resolve()
    info = json.loads((root / "meta/info.json").read_text(encoding="utf-8"))
    assert info["codebase_version"] == "v2.1"
    episodes = [json.loads(line) for line in (root / "meta/episodes.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    tasks = [json.loads(line) for line in (root / "meta/tasks.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(episodes) == info["total_episodes"]
    assert len(tasks) == info["total_tasks"]

    frame_sum = 0
    for ep in episodes:
        ei = ep["episode_index"]
        chunk = ei // int(info["chunks_size"])
        pq_path = root / info["data_path"].format(episode_chunk=chunk, episode_index=ei)
        assert pq_path.exists(), f"missing parquet: {pq_path}"
        tbl = pq.read_table(pq_path)
        assert tbl.num_rows == ep["length"], f"parquet rows {tbl.num_rows} != {ep['length']}"
        for col in ("observation.state", "observation.eef_pose", "action", "action.delta_eef", "timestamp", "next.done"):
            assert col in tbl.column_names, f"missing column {col}"
        for vkey in ("observation.images.agentview", "observation.images.wrist"):
            vp = root / info["video_path"].format(episode_chunk=chunk, video_key=vkey, episode_index=ei)
            assert vp.exists() and vp.stat().st_size > 0, f"missing video: {vp}"
            cap = cv2.VideoCapture(str(vp))
            n_vid = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.release()
            assert n_vid == ep["length"], f"video frames {n_vid} != {ep['length']} for {vp}"
        frame_sum += ep["length"]

    assert frame_sum == info["total_frames"], f"frame sum {frame_sum} != {info['total_frames']}"
    return {
        "valid": True,
        "total_episodes": info["total_episodes"],
        "total_frames": info["total_frames"],
        "total_tasks": info["total_tasks"],
        "fps": info["fps"],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h5", required=True, help="Input curated HDF5 file")
    ap.add_argument("--out", required=True, help="Output LeRobot v2.1 dataset directory")
    ap.add_argument("--fps", type=int, default=20)
    ap.add_argument("--repo-id", help="Local dataset identifier in info.json. Does not upload data.")
    ap.add_argument("--validate", action="store_true")
    args = ap.parse_args()
    info = export_h5_to_lerobot_v2(args.h5, args.out, fps=args.fps, repo_id=args.repo_id)
    print(json.dumps({"exported": {k: info[k] for k in ("codebase_version", "total_episodes", "total_frames", "total_tasks", "fps")}}, indent=2))
    if args.validate or args.repo_id:
        v = validate_lerobot_v2(args.out)
        print(json.dumps({"validated": v}, indent=2))


if __name__ == "__main__":
    main()
