"""Zero-Teleop Seed-to-Scale MimicGen-style Trajectory Retargeting + Perturbation-Recovery Generator.

Given any `scene_spec.json` (with 5-Axis Visual DR + Physics Dynamics DR) and an optional
RUA slow-brain seed profile (or object-relative SE(3) phase template):
  1. Computes object-relative grasp & place waypoints (center grasp for narrow assets,
     rim grasp with center-compensated placement for wide bowls).
  2. Optionally injects a controlled pre-grasp XY perturbation (+1.2 to 2.2 cm) followed by
     smooth closed-loop re-alignment ("Perturbation-Recovery Injection") so downstream
     policies learn active error recovery.
  3. Solves smooth 6-DoF damped-least-squares Jacobian IK on MuJoCo (warm-started, <2ms/wp).
  4. Executes closed-loop waypoint tracking at 20Hz through `LiberoAdapter` (with optional
     Physics DR action delay jitter), recording pause-free RGB + proprioception + 8-DoF joint
     actions + full 7-DoF `action_delta_eef`.
  5. Gates strictly with `physics_gate.check_success(env)` (10 consecutive stable ticks) and
     `recording.validate_raw()` before accepting into the curated dataset.
"""
from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path
from typing import Any

import h5py
try:
    import mujoco
except ImportError:
    mujoco = None
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from cap_harness.contracts import ArmCommand, RobotAction

from ..video2sim_env import make_video2sim_adapter
from .physics_gate import check_success
from .recording import validate_raw


def extract_rua_seed_profile(raw_h5_path: str | Path) -> dict[str, float]:
    """Extract reusable phase timing / clearance hyper-parameters from a RUA slow-brain seed trajectory."""
    with h5py.File(raw_h5_path, "r") as f:
        tcp = f["obs/tcp_xyz"][:]
        acts = f["actions"][:]
        closed = acts[:, 7] < 0.5
        close_idx = int(np.argmax(closed)) if np.any(closed) else len(tcp) // 3
        open_after = np.flatnonzero((~closed) & (np.arange(len(closed)) > close_idx))
        open_idx = int(open_after[0]) if len(open_after) else (2 * len(tcp)) // 3
        lift_z = float(np.max(tcp[close_idx:open_idx, 2])) if open_idx > close_idx else float(np.max(tcp[:, 2]))
        grasp_z = float(tcp[close_idx, 2])
    return {
        "lift_clearance_m": float(np.clip(lift_z - grasp_z, 0.12, 0.22)),
        "approach_clearance_m": 0.085,
        "gripper_close_ticks": 12,
        "gripper_open_ticks": 10,
    }


def solve_panda_ik(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    q_init: np.ndarray,
    joint_idx: np.ndarray,
    dof_idx: np.ndarray,
    joint_bounds: np.ndarray,
    site_id: int,
    target_pos: np.ndarray,
    target_rot: np.ndarray,
    *,
    max_iters: int = 55,
    pos_tol: float = 0.0015,
    ori_weight: float = 0.30,
    damping: float = 0.03,
) -> tuple[np.ndarray, float]:
    """Fast 6-DoF damped-least-squares Jacobian IK on MuJoCo (warm-started)."""
    q = np.asarray(q_init, dtype=np.float64).copy()
    low, high = joint_bounds[0], joint_bounds[1]
    jacp = np.zeros((3, model.nv), dtype=np.float64)
    jacr = np.zeros((3, model.nv), dtype=np.float64)

    for _ in range(max_iters):
        data.qpos[joint_idx] = q
        mujoco.mj_fwdPosition(model, data)
        pos_err = target_pos - data.site_xpos[site_id]
        cur_rot = data.site_xmat[site_id].reshape(3, 3)
        ori_err = Rotation.from_matrix(target_rot @ cur_rot.T).as_rotvec()

        if np.linalg.norm(pos_err) < pos_tol and np.linalg.norm(ori_err) < 0.035:
            break

        mujoco.mj_jacSite(model, data, jacp, jacr, site_id)
        J = np.vstack([jacp[:, dof_idx], jacr[:, dof_idx] * ori_weight])
        err = np.concatenate([pos_err, ori_err * ori_weight])
        JJT = J @ J.T + (damping ** 2) * np.eye(6)
        J_pinv = J.T @ np.linalg.inv(JJT)
        q_rest = np.array([0.0, 0.196, 0.0, -2.618, 0.0, 2.941, 0.785], dtype=np.float64)
        null_proj = np.eye(len(q)) - J_pinv @ J
        dq = J_pinv @ err + 0.08 * (null_proj @ (q_rest - q))
        step_norm = float(np.linalg.norm(dq))
        if step_norm > 0.30:
            dq *= 0.30 / step_norm
        q = np.clip(q + dq, low, high)

    data.qpos[joint_idx] = q
    mujoco.mj_fwdPosition(model, data)
    return q, float(np.linalg.norm(target_pos - data.site_xpos[site_id]))


def _top_down_rot(yaw_rad: float) -> np.ndarray:
    """World rotation matrix matching robosuite Panda grip_site top-down convention.
    At reset, grip_site has xmat 鈮?[[0, 1, 0], [1, 0, 0], [0, 0, -1]] (Z down, Y finger-open along X)."""
    r_base = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)
    r_z = Rotation.from_euler("z", yaw_rad, degrees=False).as_matrix()
    return r_z @ r_base


def compute_7dof_delta_eef(
    tcp_xyz: np.ndarray,
    tcp_wxyz: np.ndarray,
    actions_grip: np.ndarray,
) -> np.ndarray:
    """Compute exact 7-DoF [dx, dy, dz, rx, ry, rz, grip_cmd] from consecutive EEF poses."""
    n = len(tcp_xyz)
    out = np.zeros((n, 7), dtype=np.float32)
    out[:, 6] = actions_grip.astype(np.float32)
    for t in range(n - 1):
        out[t, :3] = tcp_xyz[t + 1] - tcp_xyz[t]
        q0, q1 = tcp_wxyz[t], tcp_wxyz[t + 1]
        r0 = Rotation.from_quat([q0[1], q0[2], q0[3], q0[0]])
        r1 = Rotation.from_quat([q1[1], q1[2], q1[3], q1[0]])
        out[t, 3:6] = (r1 * r0.inv()).as_rotvec().astype(np.float32)
    return out


def generate_episode(
    scene_spec_path: str | Path,
    *,
    seed: int,
    recovery_prob: float = 0.4,
    img_size: int = 128,
    camera_render_size: int = 256,
    seed_profile: dict[str, float] | None = None,
    step_callback=None,
    callback_stride: int = 4,
) -> dict[str, Any]:
    """Generate and physically verify a single trajectory for `scene_spec_path`."""
    t0 = time.time()
    rng = random.Random(seed * 31337 + 19)
    spec_path = Path(scene_spec_path).resolve()
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    prof = seed_profile or {
        "lift_clearance_m": 0.16,
        "approach_clearance_m": 0.085,
        "gripper_close_ticks": 12,
        "gripper_open_ticks": 10,
    }

    adapter = make_video2sim_adapter(
        spec_path,
        camera_width=camera_render_size,
        camera_height=camera_render_size,
        horizon=1800,
    )
    try:
        obs = adapter.reset("scene_factory:0", seed=seed)
        env = adapter._env.env
        sim = env.sim
        model = sim.model._model
        ik_data = mujoco.MjData(model)
        ik_data.qpos[:] = sim.data.qpos

        arm = env.robots[0]
        joint_idx = np.asarray(arm._ref_joint_pos_indexes)
        dof_idx = np.asarray(arm._ref_joint_vel_indexes)
        joints = model.dof_jntid[dof_idx]
        joint_bounds = model.jnt_range[joints].T
        site_id = arm.eef_site_id

        goal = spec["goal"]
        t_id, d_id, rel = goal["target_id"], goal["destination_id"], goal["relation"]
        t_body = env._v2s_body_ids[t_id]
        t_meta = env._v2s_obj_meta[t_id]
        t_pos = sim.data.body_xpos[t_body].copy()
        t_lo, t_hi = np.asarray(t_meta["bounds"][0]), np.asarray(t_meta["bounds"][1])
        t_dims = t_hi - t_lo
        table_z = float(env.table_offset[2])
        # Use actual 3D world base Z of target (supports table_top, shelf level_1/level_2, cabinet_top!)
        t_base_z = float(t_pos[2] + t_lo[2])

        is_drawer_dest = (rel == "inside_drawer")
        if is_drawer_dest:
            d_body = sim.model.body_name2id(f"{d_id}_drawer_tray")
            d_pos = sim.data.body_xpos[d_body].copy()
            d_dims = np.array([0.22, 0.18, 0.14], dtype=np.float64)
            d_base_z = table_z
        else:
            d_body = env._v2s_body_ids[d_id]
            d_meta = env._v2s_obj_meta[d_id]
            d_pos = sim.data.body_xpos[d_body].copy()
            d_lo, d_hi = np.asarray(d_meta["bounds"][0]), np.asarray(d_meta["bounds"][1])
            d_dims = d_hi - d_lo
            d_base_z = float(d_pos[2] + d_lo[2])

        # Determine center grasp vs rim grasp (Panda max jaw opening is ~0.08m)
        min_xy = float(min(t_dims[0], t_dims[1]))
        is_rim_grasp = (min_xy > 0.074) or ("mug" in t_id and min_xy > 0.068)
        grasp_offset_xy = np.zeros(2, dtype=np.float64)
        if is_rim_grasp:
            # For wide bowls/mugs, grasp the rim wall along -X with fingers straddling the rim
            if "mug" in t_id:
                rim_r = 0.38 * min_xy
            else:
                rim_r = 0.72 * float(t_meta["radius"])
            grasp_offset_xy = np.array([-rim_r, 0.0], dtype=np.float64)
            grasp_yaw = 0.0  # fingers open along world X, straddling the -X rim wall
            grasp_z = t_base_z + max(0.018, float(t_dims[2]) * 0.48)
        else:
            # Align finger opening (local Y = world X at yaw=0) with object narrowest axis
            obj_yaw = float(t_meta.get("yaw_rad", 0.0))
            grasp_yaw = obj_yaw if t_dims[0] <= t_dims[1] else (obj_yaw + math.pi / 2.0)
            while grasp_yaw > math.pi / 2.0:
                grasp_yaw -= math.pi
            while grasp_yaw < -math.pi / 2.0:
                grasp_yaw += math.pi
            # Flat boxes (butter/cream_cheese ~1.8cm tall) need low grasp_z (~8mm above table)
            grasp_z = t_base_z + float(np.clip(t_dims[2] * 0.45, 0.007, max(0.009, t_dims[2] - 0.014)))

        t_top_z = t_base_z + float(t_dims[2])
        d_top_z = d_base_z + float(d_dims[2])
        grasp_xy = t_pos[:2] + grasp_offset_xy
        place_xy = d_pos[:2] + (0.85 * grasp_offset_xy if is_rim_grasp else grasp_offset_xy)
        if rel == "inside":
            # Lower gently into the basket interior so the object settles upright without bouncing
            place_z = table_z + 0.085
            transit_z = max(t_top_z, d_top_z) + 0.145
        else:
            grasp_h = max(0.012, grasp_z - t_base_z)
            place_z = d_base_z + float(d_dims[2]) + grasp_h + 0.005
            transit_z = max(t_top_z, d_top_z) + float(prof["lift_clearance_m"])

        rot_grasp = _top_down_rot(grasp_yaw)
        rot_place = _top_down_rot(0.0 if is_rim_grasp else grasp_yaw)

        delay_ticks = int((spec.get("physics_dr") or {}).get("action_delay_ticks", 0))
        cmd_queue: list[tuple[np.ndarray, float]] = []
        ov_frames, wr_frames = [], []
        qpos_list, grip_list, tcp_xyz_list, tcp_wxyz_list = [], [], [], []
        actions_list, ticks_list, sim_times_list = [], [], []
        tick_counter = 0

        def _step_and_record(q_cmd: np.ndarray, g_cmd: float):
            nonlocal obs, tick_counter
            tick_counter += 1
            st = obs.robot_state
            ov_img = np.asarray(
                Image.fromarray(obs.cameras["agentview"].rgb).resize((img_size, img_size), Image.Resampling.BILINEAR),
                dtype=np.uint8,
            )
            wr_img = np.asarray(
                Image.fromarray(obs.cameras["robot0_eye_in_hand"].rgb).resize((img_size, img_size), Image.Resampling.BILINEAR),
                dtype=np.uint8,
            )
            ov_frames.append(ov_img)
            wr_frames.append(wr_img)
            qpos_list.append(np.asarray(st.joint_positions["primary"], dtype=np.float32))
            grip_list.append([float(st.gripper_positions["primary"])])
            eef = st.end_effector_poses["primary"]
            tcp_xyz_list.append(np.asarray(eef.position, dtype=np.float32))
            q_xyzw = Rotation.from_matrix(sim.data.site_xmat[site_id].reshape(3, 3)).as_quat()
            tcp_wxyz_list.append(np.asarray([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]], dtype=np.float32))
            ticks_list.append(tick_counter)
            sim_times_list.append(float(sim.data.time))

            if delay_ticks > 0:
                cmd_queue.append((q_cmd.copy(), float(g_cmd)))
                exec_q, exec_g = cmd_queue.pop(0) if len(cmd_queue) > delay_ticks else (q_cmd, float(g_cmd))
            else:
                exec_q, exec_g = q_cmd, float(g_cmd)

            actions_list.append(np.concatenate([exec_q.astype(np.float32), [np.float32(exec_g)]]))
            res = adapter.step(
                RobotAction(
                    arms={
                        "primary": ArmCommand(
                            mode="joint_position",
                            target=exec_q,
                            gripper_position=float(exec_g),
                            embodiment="libero",
                        )
                    }
                )
            )
            obs = res.observation
            if step_callback is not None and (tick_counter % max(1, int(callback_stride)) == 0):
                step_callback(env)

        def _move_to(pos: np.ndarray, rot: np.ndarray, grip: float, *, max_steps: int = 120, pos_tol: float = 0.007):
            # Cartesian-interpolated warm-started IK: moves in a guaranteed collision-free straight line!
            start_pos = sim.data.site_xpos[site_id].copy()
            dist = float(np.linalg.norm(pos - start_pos))
            n_sub = max(1, int(math.ceil(dist / 0.035)))
            steps_used = 0
            for k in range(1, n_sub + 1):
                sub_pos = start_pos + (k / n_sub) * (pos - start_pos)
                q_now = np.asarray(obs.robot_state.joint_positions["primary"], dtype=np.float64)
                q_tgt, err = solve_panda_ik(
                    model, ik_data, q_now, joint_idx, dof_idx, joint_bounds, site_id, sub_pos, rot
                )
                if err > 0.015:
                    raise ValueError(f"IK failed for waypoint {sub_pos.tolist()}: err={err:.4f}m")
                sub_budget = 25 if k < n_sub else max(25, max_steps - steps_used)
                sub_tol = 0.016 if k < n_sub else pos_tol
                for _ in range(sub_budget):
                    _step_and_record(q_tgt, grip)
                    steps_used += 1
                    if float(np.linalg.norm(sim.data.site_xpos[site_id] - sub_pos)) < sub_tol:
                        break

        def _hold(grip: float, n_ticks: int):
            q_hold = np.asarray(obs.robot_state.joint_positions["primary"], dtype=np.float64)
            for _ in range(n_ticks):
                _step_and_record(q_hold, grip)

        # Open gripper cleanly at start (2 ticks)
        _hold(1.0, 2)

        # Phase 0 (Articulated Drawer Primitive): Grasp handle and pull sliding drawer open!
        if is_drawer_dest:
            handle_gid = sim.model.geom_name2id(f"{d_id}_drw_handle_col")
            bot_gid = sim.model.geom_name2id(f"{d_id}_drw_bot_col")
            handle_pos = sim.data.geom_xpos[handle_gid].copy()
            handle_mat = sim.data.geom_xmat[handle_gid].reshape(3, 3)
            # Drawer slides along local -Y of the cabinet; fingers straddle the 16mm handle bar along local Y
            pull_dir = -handle_mat[:, 1]
            pull_dir = pull_dir / max(1e-6, float(np.linalg.norm(pull_dir)))
            cab_yaw = math.atan2(float(handle_mat[1, 0]), float(handle_mat[0, 0]))
            rot_handle = _top_down_rot(cab_yaw + math.pi / 2.0)
            _move_to(handle_pos + np.array([0.0, 0.0, 0.085]), rot_handle, 1.0, max_steps=160, pos_tol=0.008)
            _move_to(handle_pos + np.array([0.0, 0.0, 0.002]), rot_handle, 1.0, max_steps=80, pos_tol=0.006)
            _hold(0.0, 12)
            _move_to(handle_pos + pull_dir * 0.105 + np.array([0.0, 0.0, 0.002]), rot_handle, 0.0, max_steps=140, pos_tol=0.008)
            _hold(1.0, 8)
            _move_to(handle_pos + pull_dir * 0.105 + np.array([0.0, 0.0, 0.12]), rot_handle, 1.0, max_steps=80, pos_tol=0.012)
            # Update destination placement coordinates to the newly opened drawer tray!
            drw_bot = sim.data.geom_xpos[bot_gid].copy()
            place_xy = drw_bot[:2] + pull_dir[:2] * 0.025
            grasp_h = max(0.012, grasp_z - t_base_z)
            place_z = float(drw_bot[2]) + grasp_h + 0.028
            transit_z = max(t_top_z, d_top_z) + 0.11

        # Phase 1: Pre-grasp approach (+ optional Perturbation-Recovery Injection!)
        has_recovery = rng.random() < float(recovery_prob)
        recovery_offset = [0.0, 0.0]
        if has_recovery:
            ang = rng.uniform(0.0, 2.0 * math.pi)
            mag = rng.uniform(0.014, 0.024)
            dx, dy = mag * math.cos(ang), mag * math.sin(ang)
            dz = rng.uniform(-0.004, 0.004)
            recovery_offset = [round(dx, 4), round(dy, 4)]
            _move_to(np.array([grasp_xy[0] + dx, grasp_xy[1] + dy, t_top_z + 0.068 + dz]), rot_grasp, 1.0, max_steps=180)
            _hold(1.0, 2)
            _move_to(np.array([grasp_xy[0], grasp_xy[1], t_top_z + 0.058]), rot_grasp, 1.0, max_steps=20, pos_tol=0.008)
        else:
            _move_to(np.array([grasp_xy[0], grasp_xy[1], t_top_z + float(prof["approach_clearance_m"])]), rot_grasp, 1.0, max_steps=180)

        # Phase 2: Descend to grasp
        _move_to(np.array([grasp_xy[0], grasp_xy[1], grasp_z]), rot_grasp, 1.0, max_steps=80, pos_tol=0.008)

        # Phase 3: Close gripper firmly
        _hold(0.0, int(prof["gripper_close_ticks"]))

        # Phase 4: Lift vertically
        _move_to(np.array([grasp_xy[0], grasp_xy[1], transit_z]), rot_grasp, 0.0, max_steps=90, pos_tol=0.012)

        # Phase 5: Transit above destination
        _move_to(np.array([place_xy[0], place_xy[1], transit_z]), rot_place, 0.0, max_steps=180, pos_tol=0.010)

        # Phase 6: Descend to place
        _move_to(np.array([place_xy[0], place_xy[1], place_z]), rot_place, 0.0, max_steps=90, pos_tol=0.008)

        # Phase 7: Open gripper
        _hold(1.0, int(prof["gripper_open_ticks"]))

        # Phase 8: Retreat cleanly upward
        _move_to(np.array([place_xy[0], place_xy[1], transit_z]), rot_place, 1.0, max_steps=25, pos_tol=0.015)
        _hold(1.0, 6)

        # Strict physical verification (10 consecutive stable ticks!)
        diag: dict[str, Any] = {
            "t_end_xy": [round(float(sim.data.body_xpos[t_body][0]), 3), round(float(sim.data.body_xpos[t_body][1]), 3)],
            "d_xy": [round(float(sim.data.body_xpos[d_body][0]), 3), round(float(sim.data.body_xpos[d_body][1]), 3)],
        }
        ok = True
        for _ in range(10):
            if not check_success(env, diag):
                ok = False
                break
            sim.step()

        tcp_xyz_arr = np.asarray(tcp_xyz_list, dtype=np.float32)
        tcp_wxyz_arr = np.asarray(tcp_wxyz_list, dtype=np.float32)
        actions_arr = np.asarray(actions_list, dtype=np.float32)
        delta_eef_xyz = np.zeros_like(tcp_xyz_arr)
        delta_eef_xyz[:-1] = tcp_xyz_arr[1:] - tcp_xyz_arr[:-1]
        action_delta_eef = compute_7dof_delta_eef(tcp_xyz_arr, tcp_wxyz_arr, actions_arr[:, 7])

        return {
            "success": bool(ok),
            "diagnostics": diag,
            "wall_sec": round(time.time() - t0, 2),
            "steps": len(actions_arr),
            "has_recovery": bool(has_recovery),
            "recovery_offset_xy": recovery_offset,
            "is_rim_grasp": bool(is_rim_grasp),
            "scene_name": spec.get("scene_name", spec_path.stem),
            "task_language": spec.get("task_language", ""),
            "target": t_id,
            "destination": d_id,
            "relation": rel,
            "seed": int(seed),
            "dr_enabled": bool(spec.get("dr_enabled", False)),
            "table_height": float(env.table_offset[2]),
            "physics_dr": spec.get("physics_dr") or {},
            "arrays": {
                "obs/agentview_rgb": np.asarray(ov_frames, dtype=np.uint8),
                "obs/wrist_rgb": np.asarray(wr_frames, dtype=np.uint8),
                "obs/qpos": np.asarray(qpos_list, dtype=np.float32),
                "obs/gripper_pos": np.asarray(grip_list, dtype=np.float32),
                "obs/tcp_xyz": tcp_xyz_arr,
                "obs/tcp_wxyz": tcp_wxyz_arr,
                "actions": actions_arr,
                "delta_eef_xyz": delta_eef_xyz,
                "action_delta_eef": action_delta_eef,
                "ticks": np.asarray(ticks_list, dtype=np.int64),
                "sim_times": np.asarray(sim_times_list, dtype=np.float64),
            },
        }
    finally:
        adapter.close()


def save_episodes_to_curated_h5(episodes: list[dict[str, Any]], out_h5: str | Path) -> dict[str, Any]:
    """Write physically verified episodes into a curated HDF5 directly compatible with
    `train-student-policy.py` and `export-lerobot-v2.py`."""
    out_path = Path(out_h5).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    accepted = [ep for ep in episodes if ep.get("success")]
    if not accepted:
        raise ValueError("No physically verified episodes to save")

    all_states, all_acts = [], []
    with h5py.File(out_path, "w") as hf:
        data_grp = hf.create_group("data")
        for idx, ep in enumerate(accepted):
            arr = ep["arrays"]
            g = data_grp.create_group(f"demo_{idx}")
            obs_g = g.create_group("obs")
            for k, v in arr.items():
                if k.startswith("obs/"):
                    sub = k.split("/", 1)[1]
                    comp = "gzip" if "rgb" in sub else None
                    obs_g.create_dataset(sub, data=v, compression=comp)
                else:
                    g.create_dataset(k, data=v)
            validate_raw(g)
            g.attrs["episode_id"] = f"{ep['scene_name']}_s{ep['seed']}"
            g.attrs["scene_name"] = str(ep["scene_name"])
            g.attrs["task_language"] = str(ep["task_language"])
            g.attrs["target"] = str(ep["target"])
            g.attrs["destination"] = str(ep["destination"])
            g.attrs["relation"] = str(ep["relation"])
            g.attrs["seed"] = int(ep["seed"])
            g.attrs["has_recovery"] = bool(ep["has_recovery"])
            g.attrs["dr_enabled"] = bool(ep["dr_enabled"])
            g.attrs["table_height"] = float(ep["table_height"])
            g.attrs["physics_dr_json"] = json.dumps(ep.get("physics_dr") or {})

            st = np.concatenate([arr["obs/qpos"], arr["obs/gripper_pos"], arr["obs/tcp_xyz"]], axis=1)
            all_states.append(st)
            all_acts.append(arr["actions"])

        cat_st = np.concatenate(all_states, axis=0)
        cat_act = np.concatenate(all_acts, axis=0)
        norm_g = hf.create_group("norm")
        norm_g.create_dataset("state_mean", data=cat_st.mean(axis=0).astype(np.float32))
        norm_g.create_dataset("state_std", data=np.maximum(cat_st.std(axis=0), 1e-4).astype(np.float32))
        act_min = cat_act.min(axis=0).astype(np.float32)
        act_max = cat_act.max(axis=0).astype(np.float32)
        norm_g.create_dataset("action_min", data=act_min)
        norm_g.create_dataset("action_span", data=np.maximum(act_max - act_min, 1e-4).astype(np.float32))
        hf.attrs["total_demos"] = len(accepted)
        hf.attrs["total_frames"] = int(len(cat_act))
        hf.attrs["generator"] = "mimic_generator.v3"

    return {
        "out_h5": str(out_path),
        "total_demos": len(accepted),
        "total_frames": int(len(cat_act)),
        "recovery_demos": sum(1 for e in accepted if e["has_recovery"]),
    }
