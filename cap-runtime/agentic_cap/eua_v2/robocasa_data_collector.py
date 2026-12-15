#!/usr/bin/env python3
"""Full-kitchen RoboCasa 1.0.1 mobile-manipulation trajectory collector + LeRobot v2.1 exporter.

Runs inside `/home/li/projects/robocasa-ws/.venv/bin/python`.
Only physically verified episodes (`env._check_success() == True`) are accepted and exported.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation

os.environ.setdefault("MUJOCO_GL", "egl")

CAMERAS = [
    ("robot0_agentview_left", "observation.images.left"),
    ("robot0_agentview_right", "observation.images.right"),
    ("robot0_eye_in_hand", "observation.images.wrist"),
]


def _base_R(obs: Dict[str, Any]) -> np.ndarray:
    return Rotation.from_quat(obs["robot0_base_quat"]).as_matrix()


def _extract_state(obs: Dict[str, Any]) -> np.ndarray:
    return np.concatenate([
        np.asarray(obs["robot0_eef_pos"], dtype=np.float32).reshape(3),
        np.asarray(obs["robot0_eef_quat"], dtype=np.float32).reshape(4),
        np.asarray(obs["robot0_gripper_qpos"], dtype=np.float32).reshape(-1)[:2],
        np.asarray(obs["robot0_joint_pos"], dtype=np.float32).reshape(-1)[:7],
    ]).astype(np.float32)


def _extract_frames(obs: Dict[str, Any]) -> Dict[str, np.ndarray]:
    out = {}
    for cam, key in CAMERAS:
        img = obs[f"{cam}_image"]
        out[key] = np.flipud(img).copy()
    return out


class EpisodeRecorder:
    def __init__(self, env: Any):
        self.env = env
        self.states: List[np.ndarray] = []
        self.actions: List[np.ndarray] = []
        self.frames: Dict[str, List[np.ndarray]] = {k: [] for _, k in CAMERAS}

    def step(self, obs: Dict[str, Any], act: np.ndarray) -> Dict[str, Any]:
        self.states.append(_extract_state(obs))
        self.actions.append(np.asarray(act, dtype=np.float32).copy())
        fr = _extract_frames(obs)
        for k, v in fr.items():
            self.frames[k].append(v)
        next_obs, _, _, _ = self.env.step(act)
        return next_obs


def _move_base_to_xy(
    rec: EpisodeRecorder,
    obs: Dict[str, Any],
    target_xy: np.ndarray,
    grip: float = -1.0,
    standoff: float = 0.46,
    max_steps: int = 100,
) -> Dict[str, Any]:
    env = rec.env
    for _ in range(max_steps):
        bp = obs["robot0_base_pos"][:2]
        R = _base_R(obs)
        err_w = np.array([target_xy[0] - bp[0], target_xy[1] - bp[1], 0.0])
        err_b = R.T @ err_w
        dx_b = err_b[0] - standoff
        dy_b = err_b[1]
        if abs(dx_b) < 0.025 and abs(dy_b) < 0.025:
            break
        act = np.zeros(env.action_dim, dtype=np.float64)
        act[6] = grip
        act[7] = np.clip(dx_b * 3.0, -0.8, 0.8)
        act[8] = np.clip(dy_b * 3.0, -0.8, 0.8)
        act[11] = 1.0
        obs = rec.step(obs, act)
    return obs


def _move_eef_to(
    rec: EpisodeRecorder,
    obs: Dict[str, Any],
    target_w: np.ndarray,
    grip: float = -1.0,
    max_steps: int = 80,
    tol: float = 0.008,
) -> Dict[str, Any]:
    env = rec.env
    for _ in range(max_steps):
        R = _base_R(obs)
        err_w = target_w - obs["robot0_eef_pos"]
        if np.linalg.norm(err_w) < tol:
            break
        err_b = R.T @ err_w
        act = np.zeros(env.action_dim, dtype=np.float64)
        act[0:3] = np.clip(err_b * 8.0, -1.0, 1.0)
        act[6] = grip
        act[11] = -1.0
        obs = rec.step(obs, act)
    return obs


def _hold_grip(rec: EpisodeRecorder, obs: Dict[str, Any], grip: float, steps: int = 20) -> Dict[str, Any]:
    env = rec.env
    for _ in range(steps):
        act = np.zeros(env.action_dim, dtype=np.float64)
        act[6] = grip
        act[11] = -1.0
        obs = rec.step(obs, act)
    return obs


def _get_destination_pos(env: Any, obs: Dict[str, Any], task: str) -> Tuple[np.ndarray, float]:
    if "Stove" in task and "container" in env.objects:
        bid = env.sim.model.body_name2id(env.objects["container"].root_body)
        return np.array(env.sim.data.body_xpos[bid], dtype=float), 0.08
    if "Microwave" in task and "container_pos" in obs:
        return np.array(obs["container_pos"], dtype=float), 0.08
    if "Sink" in task and hasattr(env, "sink"):
        return np.array(env.sink.pos, dtype=float), 0.10
    if "Cabinet" in task and hasattr(env, "cab"):
        cp = np.array(env.cab.pos, dtype=float)
        cs = np.array(env.cab.size, dtype=float)
        # Bottom interior shelf of upper cabinet
        return np.array([cp[0], cp[1], cp[2] - cs[2] * 0.5 + 0.08], dtype=float), 0.09
    if "Stove" in task and hasattr(env, "stove"):
        return np.array(env.stove.pos, dtype=float), 0.35
    if "Counter" in task and hasattr(env, "counter"):
        return np.array(env.counter.pos, dtype=float), 0.10
    for attr in ("sink", "stove", "cab", "microwave", "counter"):
        if hasattr(env, attr):
            return np.array(getattr(env, attr).pos, dtype=float), 0.10
    raise RuntimeError(f"Could not determine destination fixture for task {task}")


def run_close_drawer_episode(env: Any, task: str, obs: Optional[Dict[str, Any]] = None) -> Tuple[bool, EpisodeRecorder, Dict[str, Any]]:
    if obs is None:
        obs = env.reset()
    rec = EpisodeRecorder(env)
    drw = env.drawer
    drw_p = np.array(drw.pos, dtype=float)
    R = _base_R(obs)
    # Stage 1: Stand 0.74m in front of drawer center, position closed gripper in front of extended drawer face
    obs = _move_base_to_xy(rec, obs, drw_p[:2], grip=1.0, standoff=0.74, max_steps=110)
    R = _base_R(obs)
    front_start = drw_p + R @ np.array([-0.56, 0.0, 0.0])
    front_mid = drw_p + R @ np.array([-0.30, 0.0, 0.0])
    obs = _move_eef_to(rec, obs, front_start + np.array([0.0, 0.0, 0.16]), grip=1.0, max_steps=60, tol=0.02)
    obs = _move_eef_to(rec, obs, front_start, grip=1.0, max_steps=60, tol=0.015)
    obs = _move_eef_to(rec, obs, front_mid, grip=1.0, max_steps=70, tol=0.015)
    # Stage 2: Advance mobile base closer (0.52m) and push drawer completely flush!
    obs = _move_base_to_xy(rec, obs, drw_p[:2], grip=1.0, standoff=0.52, max_steps=60)
    R = _base_R(obs)
    front_closed = drw_p + R @ np.array([-0.14, 0.0, 0.0])
    obs = _move_eef_to(rec, obs, front_closed, grip=1.0, max_steps=70, tol=0.015)
    obs = _hold_grip(rec, obs, grip=1.0, steps=12)
    ok = bool(env._check_success())
    meta = {
        "task": task,
        "lang": env.get_ep_meta().get("lang", task),
        "layout_id": int(getattr(env, "layout_id", -1)),
        "style_id": int(getattr(env, "style_id", -1)),
        "lifted_m": 0.0,
        "steps": len(rec.actions),
        "success": ok,
    }
    return ok, rec, meta


def run_pick_place_episode(env: Any, task: str, obs: Optional[Dict[str, Any]] = None) -> Tuple[bool, EpisodeRecorder, Dict[str, Any]]:
    if "CloseDrawer" in task:
        return run_close_drawer_episode(env, task, obs=obs)
    if obs is None:
        obs = env.reset()
    rec = EpisodeRecorder(env)
    obj_p = np.array(obs["obj_pos"], dtype=float).copy()
    dest_p, drop_dz = _get_destination_pos(env, obs, task)

    obs = _move_base_to_xy(rec, obs, obj_p[:2], grip=-1.0, standoff=0.46)
    obs = _move_eef_to(rec, obs, obj_p + np.array([0.0, 0.0, 0.14]), grip=-1.0)
    obs = _move_eef_to(rec, obs, obj_p + np.array([0.0, 0.0, -0.010]), grip=-1.0)
    obs = _hold_grip(rec, obs, grip=1.0, steps=22)
    lift_z = max(obj_p[2] + 0.24, dest_p[2] + drop_dz + 0.08)
    obs = _move_eef_to(rec, obs, np.array([obj_p[0], obj_p[1], lift_z]), grip=1.0, max_steps=90)
    lifted_m = float(obs["obj_pos"][2] - obj_p[2])

    # For upper cabinets / microwaves, approach from slightly in front before inserting horizontally
    if "Cabinet" in task or "Microwave" in task:
        obs = _move_base_to_xy(rec, obs, dest_p[:2], grip=1.0, standoff=0.52)
        R = _base_R(obs)
        entry_p = dest_p + R @ np.array([-0.24, 0.0, drop_dz + 0.04])
        obs = _move_eef_to(rec, obs, entry_p, grip=1.0, max_steps=90, tol=0.018)
        obs = _move_eef_to(rec, obs, dest_p + np.array([0.0, 0.0, drop_dz]), grip=1.0, max_steps=90, tol=0.018)
        obs = _hold_grip(rec, obs, grip=-1.0, steps=18)
        obs = _move_eef_to(rec, obs, entry_p, grip=-1.0, max_steps=45, tol=0.02)
    else:
        obs = _move_base_to_xy(rec, obs, dest_p[:2], grip=1.0, standoff=0.46)
        obs = _move_eef_to(rec, obs, np.array([dest_p[0], dest_p[1], lift_z]), grip=1.0, max_steps=85)
        obs = _move_eef_to(rec, obs, np.array([dest_p[0], dest_p[1], dest_p[2] + drop_dz]), grip=1.0, max_steps=85)
        obs = _hold_grip(rec, obs, grip=-1.0, steps=18)
        obs = _move_eef_to(rec, obs, np.array([dest_p[0], dest_p[1], lift_z]), grip=-1.0, max_steps=35)

    ok = bool(env._check_success())
    meta = {
        "task": task,
        "lang": env.get_ep_meta().get("lang", task),
        "layout_id": int(getattr(env, "layout_id", -1)),
        "style_id": int(getattr(env, "style_id", -1)),
        "lifted_m": round(lifted_m, 4),
        "steps": len(rec.actions),
        "success": ok,
    }
    return ok, rec, meta


def export_lerobot_v21(
    out_dir: Path,
    episodes: List[Tuple[EpisodeRecorder, Dict[str, Any]]],
    fps: int = 20,
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_dir = out_dir / "meta"
    data_dir = out_dir / "data" / "chunk-000"
    meta_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)
    for _, vkey in CAMERAS:
        (out_dir / "videos" / "chunk-000" / vkey).mkdir(parents=True, exist_ok=True)

    task_to_idx: Dict[str, int] = {}
    episodes_jsonl: List[Dict[str, Any]] = []
    episodes_stats_jsonl: List[Dict[str, Any]] = []
    global_idx = 0

    for ep_idx, (rec, meta) in enumerate(episodes):
        lang = meta["lang"]
        if lang not in task_to_idx:
            task_to_idx[lang] = len(task_to_idx)
        t_idx = task_to_idx[lang]
        n = len(rec.actions)
        states_arr = np.stack(rec.states, axis=0)
        actions_arr = np.stack(rec.actions, axis=0)

        table = pa.table({
            "observation.state": pa.array([row.tolist() for row in states_arr], type=pa.list_(pa.float32(), 16)),
            "action": pa.array([row.tolist() for row in actions_arr], type=pa.list_(pa.float32(), actions_arr.shape[1])),
            "episode_index": pa.array([ep_idx] * n, type=pa.int64()),
            "frame_index": pa.array(list(range(n)), type=pa.int64()),
            "timestamp": pa.array([i / float(fps) for i in range(n)], type=pa.float32()),
            "next.done": pa.array([i == n - 1 for i in range(n)], type=pa.bool_()),
            "index": pa.array(list(range(global_idx, global_idx + n)), type=pa.int64()),
            "task_index": pa.array([t_idx] * n, type=pa.int64()),
        })
        pq.write_table(table, data_dir / f"episode_{ep_idx:06d}.parquet")
        global_idx += n

        for _, vkey in CAMERAS:
            vpath = out_dir / "videos" / "chunk-000" / vkey / f"episode_{ep_idx:06d}.mp4"
            fh, fw, _ = rec.frames[vkey][0].shape
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            vw = cv2.VideoWriter(str(vpath), fourcc, float(fps), (fw, fh))
            if not vw.isOpened():
                raise RuntimeError(f"cv2.VideoWriter failed to open {vpath}")
            for frame in rec.frames[vkey]:
                vw.write(cv2.cvtColor(np.ascontiguousarray(frame, dtype=np.uint8), cv2.COLOR_RGB2BGR))
            vw.release()

        episodes_jsonl.append({
            "episode_index": ep_idx,
            "tasks": [lang],
            "length": n,
            "robocasa_task": meta["task"],
            "layout_id": meta["layout_id"],
            "style_id": meta["style_id"],
        })
        episodes_stats_jsonl.append({
            "episode_index": ep_idx,
            "stats": {
                "observation.state": {
                    "min": states_arr.min(axis=0).tolist(),
                    "max": states_arr.max(axis=0).tolist(),
                    "mean": states_arr.mean(axis=0).tolist(),
                    "std": states_arr.std(axis=0).tolist(),
                    "count": [n],
                },
                "action": {
                    "min": actions_arr.min(axis=0).tolist(),
                    "max": actions_arr.max(axis=0).tolist(),
                    "mean": actions_arr.mean(axis=0).tolist(),
                    "std": actions_arr.std(axis=0).tolist(),
                    "count": [n],
                },
            },
        })

    (meta_dir / "tasks.jsonl").write_text(
        "\n".join(json.dumps({"task_index": idx, "task": t}, ensure_ascii=False) for t, idx in task_to_idx.items()) + "\n",
        encoding="utf-8",
    )
    (meta_dir / "episodes.jsonl").write_text(
        "\n".join(json.dumps(e, ensure_ascii=False) for e in episodes_jsonl) + "\n",
        encoding="utf-8",
    )
    (meta_dir / "episodes_stats.jsonl").write_text(
        "\n".join(json.dumps(e, ensure_ascii=False) for e in episodes_stats_jsonl) + "\n",
        encoding="utf-8",
    )

    h, w, c = episodes[0][0].frames["observation.images.left"][0].shape
    act_dim = episodes[0][0].actions[0].shape[0]
    features: Dict[str, Any] = {
        "observation.state": {"dtype": "float32", "shape": [16], "names": ["eef_x", "eef_y", "eef_z", "eef_qx", "eef_qy", "eef_qz", "eef_qw", "grip_l", "grip_r", "j0", "j1", "j2", "j3", "j4", "j5", "j6"]},
        "action": {"dtype": "float32", "shape": [act_dim], "names": [f"a{i}" for i in range(act_dim)]},
        "episode_index": {"dtype": "int64", "shape": [1]},
        "frame_index": {"dtype": "int64", "shape": [1]},
        "timestamp": {"dtype": "float32", "shape": [1]},
        "next.done": {"dtype": "bool", "shape": [1]},
        "index": {"dtype": "int64", "shape": [1]},
        "task_index": {"dtype": "int64", "shape": [1]},
    }
    for _, vkey in CAMERAS:
        features[vkey] = {
            "dtype": "video",
            "shape": [h, w, c],
            "names": ["height", "width", "channel"],
            "video_info": {"video.fps": float(fps), "video.codec": "h264", "video.pix_fmt": "yuv420p"},
        }

    info = {
        "codebase_version": "v2.1",
        "robot_type": "panda_omron",
        "total_episodes": len(episodes),
        "total_frames": global_idx,
        "total_tasks": len(task_to_idx),
        "total_videos": len(episodes) * len(CAMERAS),
        "total_chunks": 1,
        "chunks_size": 1000,
        "fps": fps,
        "splits": {"train": f"0:{len(episodes)}"},
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
        "features": features,
    }
    (meta_dir / "info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    return info


def save_keyframe_gallery(out_path: Path, episodes: List[Tuple[EpisodeRecorder, Dict[str, Any]]]) -> None:
    rows = []
    for idx, (rec, meta) in enumerate(episodes[:4]):
        frames = rec.frames["observation.images.left"]
        n = len(frames)
        picks = [0, int(n * 0.35), int(n * 0.65), n - 1]
        imgs = [Image.fromarray(frames[p]) for p in picks]
        w = sum(im.width for im in imgs)
        h = imgs[0].height
        banner = Image.new("RGB", (w, 28), (22, 26, 34))
        draw = ImageDraw.Draw(banner)
        draw.text(
            (10, 6),
            f"EP {idx} [PASS] | {meta['task']} (L{meta['layout_id']} S{meta['style_id']}) | {meta['lang']} | {meta['steps']} steps",
            fill=(238, 244, 252),
        )
        row = Image.new("RGB", (w, h + 28))
        row.paste(banner, (0, 0))
        x = 0
        for im in imgs:
            row.paste(im, (x, 28))
            x += im.width
        rows.append(row)
    if rows:
        W = max(r.width for r in rows)
        H = sum(r.height for r in rows)
        gal = Image.new("RGB", (W, H), (16, 18, 22))
        y = 0
        for r in rows:
            gal.paste(r, (0, y))
            y += r.height
        gal.save(out_path)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--target-episodes", type=int, default=6)
    ap.add_argument("--max-attempts", type=int, default=14)
    ap.add_argument("--width", type=int, default=256)
    ap.add_argument("--height", type=int, default=256)
    ap.add_argument("--seed", type=int, default=100)
    args = ap.parse_args()

    import robosuite
    import robocasa  # noqa: F401
    from robosuite.controllers import load_composite_controller_config

    t0 = time.time()
    out_dir = Path(args.out_dir)
    ctrl = load_composite_controller_config(robot="PandaOmron")

    task = "PickPlaceCounterToSink"
    accepted: List[Tuple[EpisodeRecorder, Dict[str, Any]]] = []
    attempts = 0
    attempt_logs: List[Dict[str, Any]] = []

    env = robosuite.make(
        env_name=task,
        robots="PandaOmron",
        controller_configs=ctrl,
        layout_ids=None,
        style_ids=None,
        has_renderer=False,
        has_offscreen_renderer=True,
        use_camera_obs=True,
        camera_names=[c for c, _ in CAMERAS],
        camera_widths=args.width,
        camera_heights=args.height,
        obj_registries=("objaverse", "lightwheel"),
        seed=args.seed,
        ignore_done=True,
    )
    try:
        for i in range(args.max_attempts):
            if len(accepted) >= args.target_episodes:
                break
            attempts += 1
            try:
                ok, rec, meta = run_pick_place_episode(env, task)
            except Exception as exc:
                print(f"[ATTEMPT {attempts}] RESET/STEP ERR: {exc}", flush=True)
                continue
            attempt_logs.append(meta)
            print(f"[ATTEMPT {attempts}] L{meta['layout_id']} S{meta['style_id']} | {meta['lang']} | lifted={meta['lifted_m']}m | steps={meta['steps']} | SUCCESS={ok}", flush=True)
            if ok:
                accepted.append((rec, meta))
    finally:
        env.close()

    lerobot_dir = out_dir / "lerobot_v21"
    info = export_lerobot_v21(lerobot_dir, accepted) if accepted else {}
    gal_path = out_dir / "robocasa_lerobot_keyframes_gallery.png"
    if accepted:
        save_keyframe_gallery(gal_path, accepted)

    wall_s = round(time.time() - t0, 2)
    report = {
        "ok": len(accepted) > 0,
        "accepted_episodes": len(accepted),
        "total_attempts": attempts,
        "success_rate": round(len(accepted) / max(1, attempts), 4),
        "wall_sec": wall_s,
        "throughput_ep_per_hr": round(len(accepted) / max(1e-3, wall_s) * 3600.0, 1),
        "lerobot_dir": str(lerobot_dir),
        "lerobot_info": info,
        "gallery_path": str(gal_path) if accepted else "",
        "attempts": attempt_logs,
    }
    (out_dir / "collection_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("ROBOCASA_COLLECTION_REPORT:", json.dumps({k: v for k, v in report.items() if k != "attempts"}, ensure_ascii=False))
    return 0 if accepted else 1


if __name__ == "__main__":
    raise SystemExit(main())
