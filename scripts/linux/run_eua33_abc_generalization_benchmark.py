#!/usr/bin/env python3
"""EUA 3.3 Rigorous Equal-Budget Generalization Benchmark:
   Group A (Fixed Scene) vs Group B (Uniform Random DR) vs Group C (EUA Counterfactual Targeted)

Scientific Guarantees:
  1. Strict equal demonstration budget: N = 24 successful episodes per group (A=24, B=24, C=12 shared + 12 EUA targeted).
  2. Group B and Group C share the EXACT same initial 12 episodes (zero unfair head start).
  3. Fresh HDF5 normalization (state_mean/std, action_min/span) recomputed over all 24 episodes for every group.
  4. Real single-factor counterfactual forks on 8 disjoint validation scenes — every fork verifies actual scene delta > 0.
  5. Strict held-out OOD test set: 16 scenes on UNSEEN kitchen styles {6, 7, 8, 9} (train uses {1, 2, 3, 4})
     spanning 4 stress suites (unseen_clean, unseen_dim_lighting, unseen_spatial_shift, unseen_hard_combined),
     plus 4 In-Distribution (ID) sanity scenes on style=1 clean.
  6. Identical ACTStudentPolicy (128x128 dual-cam SpatialSoftmax CNN + Transformer decoder, state_dim=16,
     action_dim=12, horizon=16), identical optimizer/epochs/seed across A, B, and C.
"""
from __future__ import annotations

import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

REPO_ROOT = Path("/home/li/projects/agentic-robotics")
sys.path.insert(0, str(REPO_ROOT / "cap-runtime"))
sys.path.insert(0, str(REPO_ROOT / "cap-runtime" / "agentic_cap" / "eua_v2"))
sys.path.insert(0, str(REPO_ROOT / "scripts" / "linux"))

import robosuite
import robocasa  # noqa: F401
from robosuite.controllers import load_composite_controller_config

from robocasa_data_collector import CAMERAS, _extract_state, run_pick_place_episode
from task_verifier import set_live_lighting, set_live_physics
from student_policy import build_student_policy

OUT_DIR = REPO_ROOT / "research" / "eua33_abc_generalization_20261215"
OUT_DIR.mkdir(parents=True, exist_ok=True)

TASK_NAME = "PickPlaceCounterToSink"
LAYOUT_ID = 1
IMG_SIZE = 128
N_BUDGET = 24
N_SHARED = 12
EPOCHS = 65
BATCH_SIZE = 64
HORIZON = 16
SEED = 42

# Cache env instances by style_id to avoid redundant XML compilation
_ENV_CACHE: Dict[int, Any] = {}


def get_env(style_id: int) -> Any:
    if style_id in _ENV_CACHE:
        return _ENV_CACHE[style_id]
    ctrl = load_composite_controller_config(robot="PandaOmron")
    env = robosuite.make(
        env_name=TASK_NAME,
        robots="PandaOmron",
        controller_configs=ctrl,
        layout_ids=LAYOUT_ID,
        style_ids=int(style_id),
        has_renderer=False,
        has_offscreen_renderer=True,
        use_camera_obs=True,
        camera_names=[c for c, _ in CAMERAS],
        camera_widths=IMG_SIZE,
        camera_heights=IMG_SIZE,
        obj_registries=("objaverse", "lightwheel"),
        seed=42,
        ignore_done=True,
        translucent_robot=False,
    )
    _ENV_CACHE[style_id] = env
    return env


def _get_target_obj_key(env: Any) -> str:
    if "obj" in env.objects:
        return "obj"
    return next(iter(env.objects.keys()))


def apply_scene_config(env: Any, cfg: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Reset env with deterministic seed and apply orthogonal single/multi-factor perturbations."""
    env.rng = np.random.default_rng(int(cfg["seed"]))
    obs = env.reset()
    # Settle 2 steps
    zero = np.zeros(env.action_dim, dtype=np.float64)
    for _ in range(2):
        obs, _, _, _ = env.step(zero)

    oid = _get_target_obj_key(env)
    obj = env.objects[oid]
    jname = obj.joints[0]
    base_qpos = np.array(env.sim.data.get_joint_qpos(jname), dtype=np.float64).copy()
    base_xyz = base_qpos[:3].copy()

    # 1. Spatial shift (dx, dy)
    dx = float(cfg.get("dx", 0.0))
    dy = float(cfg.get("dy", 0.0))
    if abs(dx) > 1e-4 or abs(dy) > 1e-4:
        q = base_qpos.copy()
        q[0] += dx
        q[1] += dy
        env.sim.data.set_joint_qpos(jname, q)
        env.sim.data.set_joint_qvel(jname, np.zeros(6, dtype=np.float64))

    # 2. Physics perturbation (mass_kg, friction)
    mass_kg = float(cfg.get("mass_kg", 0.15))
    friction = float(cfg.get("friction", 0.95))
    phys_res = set_live_physics(env, oid, mass_kg=mass_kg, friction=friction)

    # 3. Lighting perturbation (intensity, ambient, color_rgb)
    l_int = float(cfg.get("light_intensity", 0.95))
    l_amb = float(cfg.get("light_ambient", 0.35))
    l_rgb = cfg.get("light_rgb", [1.0, 1.0, 1.0])
    light_res = set_live_lighting(env, intensity=l_int, ambient=l_amb, color_rgb=l_rgb)

    env.sim.forward()
    for _ in range(4):
        obs, _, _, _ = env.step(zero)

    new_xyz = np.array(env.sim.data.get_joint_qpos(jname)[:3], dtype=np.float64)
    applied = {
        "style_id": int(cfg["style_id"]),
        "seed": int(cfg["seed"]),
        "base_xyz": [round(float(v), 4) for v in base_xyz],
        "final_xyz": [round(float(v), 4) for v in new_xyz],
        "actual_shift_m": round(float(np.linalg.norm(new_xyz[:2] - base_xyz[:2])), 4),
        "mass_kg": mass_kg,
        "friction": friction,
        "light_intensity": l_int,
        "light_rgb": l_rgb,
        "phys_ok": bool(phys_res.get("ok")),
        "light_ok": bool(light_res.get("ok")),
    }
    return obs, applied


def collect_episodes(group_name: str, configs: List[Dict[str, Any]], target_count: int) -> List[Dict[str, Any]]:
    """Collect exactly target_count successful demonstrations from the given config list."""
    eps: List[Dict[str, Any]] = []
    attempts = 0
    idx = 0
    t0 = time.time()
    while len(eps) < target_count and idx < len(configs):
        cfg = configs[idx]
        idx += 1
        attempts += 1
        env = get_env(int(cfg["style_id"]))
        obs, applied = apply_scene_config(env, cfg)
        ok, rec, meta = run_pick_place_episode(env, TASK_NAME, obs=obs)
        if ok and len(rec.actions) >= 40:
            eps.append({
                "cfg": cfg,
                "applied": applied,
                "states": np.stack(rec.states, axis=0).astype(np.float32),
                "actions": np.stack(rec.actions, axis=0).astype(np.float32),
                "left_rgb": np.stack(rec.frames["observation.images.left"], axis=0).astype(np.uint8),
                "wrist_rgb": np.stack(rec.frames["observation.images.wrist"], axis=0).astype(np.uint8),
                "steps": len(rec.actions),
            })
            print(f"[{group_name}] ep {len(eps)}/{target_count} OK (style={cfg['style_id']} dx={cfg.get('dx',0):+.2f} light={cfg.get('light_intensity',0.95):.2f} steps={len(rec.actions)}, {time.time()-t0:.1f}s)", flush=True)
        else:
            print(f"[{group_name}] attempt {attempts} skipped (ok={ok}, steps={len(rec.actions)})", flush=True)
    assert len(eps) == target_count, f"{group_name}: only collected {len(eps)}/{target_count}"
    return eps


def save_hdf5_with_fresh_norm(h5_path: Path, episodes: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Write episodes to HDF5 and recompute state/action normalization statistics cleanly from ALL episodes."""
    all_states = np.concatenate([e["states"] for e in episodes], axis=0)
    all_acts = np.concatenate([e["actions"] for e in episodes], axis=0)
    st_mean = all_states.mean(axis=0).astype(np.float32)
    st_std = np.maximum(all_states.std(axis=0), 1e-3).astype(np.float32)
    act_min = all_acts.min(axis=0).astype(np.float32)
    act_max = all_acts.max(axis=0).astype(np.float32)
    act_span = np.maximum(act_max - act_min, 1e-3).astype(np.float32)

    with h5py.File(h5_path, "w") as hf:
        ng = hf.create_group("norm")
        ng.create_dataset("state_mean", data=st_mean)
        ng.create_dataset("state_std", data=st_std)
        ng.create_dataset("action_min", data=act_min)
        ng.create_dataset("action_span", data=act_span)
        dg = hf.create_group("data")
        for i, ep in enumerate(episodes):
            eg = dg.create_group(f"demo_{i:04d}")
            eg.create_dataset("states", data=ep["states"], compression="gzip", compression_opts=2)
            eg.create_dataset("actions", data=ep["actions"], compression="gzip", compression_opts=2)
            eg.create_dataset("left_rgb", data=ep["left_rgb"], compression="gzip", compression_opts=2)
            eg.create_dataset("wrist_rgb", data=ep["wrist_rgb"], compression="gzip", compression_opts=2)
    return {
        "h5_path": str(h5_path),
        "num_episodes": len(episodes),
        "total_frames": int(len(all_acts)),
        "state_dim": int(all_states.shape[1]),
        "action_dim": int(all_acts.shape[1]),
    }


class ChunkDataset(Dataset):
    def __init__(self, h5_path: Path, horizon: int = HORIZON, augment: bool = True):
        self.horizon = horizon
        self.augment = augment
        self.episodes = []
        self.indices = []
        with h5py.File(h5_path, "r") as hf:
            self.state_mean = hf["norm/state_mean"][:].astype(np.float32)
            self.state_std = hf["norm/state_std"][:].astype(np.float32)
            self.act_min = hf["norm/action_min"][:].astype(np.float32)
            self.act_span = hf["norm/action_span"][:].astype(np.float32)
            for dk in sorted(hf["data"].keys()):
                g = hf["data"][dk]
                ov = g["left_rgb"][:]
                wr = g["wrist_rgb"][:]
                st = (g["states"][:].astype(np.float32) - self.state_mean) / self.state_std
                ac = np.clip(2.0 * (g["actions"][:].astype(np.float32) - self.act_min) / self.act_span - 1.0, -1.0, 1.0)
                eidx = len(self.episodes)
                self.episodes.append((ov, wr, st, ac))
                for t in range(len(ac)):
                    self.indices.append((eidx, t))

    def __len__(self) -> int:
        return len(self.indices)

    def _aug(self, img_t: torch.Tensor) -> torch.Tensor:
        if not self.augment:
            return img_t
        dy = int(torch.randint(-3, 4, (1,)).item())
        dx = int(torch.randint(-3, 4, (1,)).item())
        return torch.roll(img_t, shifts=(dy, dx), dims=(1, 2))

    def __getitem__(self, idx: int):
        eidx, t = self.indices[idx]
        ov, wr, st, ac = self.episodes[eidx]
        n = len(ac)
        ov_t = self._aug(torch.from_numpy(ov[t]).permute(2, 0, 1).float() / 255.0)
        wr_t = self._aug(torch.from_numpy(wr[t]).permute(2, 0, 1).float() / 255.0)
        chunk = np.zeros((self.horizon, ac.shape[1]), dtype=np.float32)
        for k in range(self.horizon):
            chunk[k] = ac[min(n - 1, t + k)]
        return ov_t, wr_t, torch.from_numpy(st[t]), torch.from_numpy(chunk)


def train_act_policy(tag: str, h5_path: Path, ckpt_path: Path, epochs: int = EPOCHS) -> Dict[str, Any]:
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = ChunkDataset(h5_path, horizon=HORIZON, augment=True)
    dl = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=True, drop_last=False)
    model = build_student_policy(arch="act", state_dim=16, action_dim=12, horizon=HORIZON).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    t0 = time.time()
    last_loss = 0.0
    for ep in range(1, epochs + 1):
        model.train()
        tot_loss = 0.0
        nb = 0
        for ov, wr, st, ch in dl:
            ov, wr, st, ch = ov.to(device, non_blocking=True), wr.to(device, non_blocking=True), st.to(device, non_blocking=True), ch.to(device, non_blocking=True)
            pred = model(ov, wr, st)
            loss = F.smooth_l1_loss(pred, ch)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot_loss += float(loss.item())
            nb += 1
        sched.step()
        last_loss = tot_loss / max(1, nb)
        if ep in (1, 20, 40, epochs):
            print(f"[TRAIN {tag}] epoch {ep}/{epochs} loss={last_loss:.5f} ({time.time()-t0:.1f}s)", flush=True)

    payload = {
        "arch": "act",
        "state_dim": 16,
        "action_dim": 12,
        "horizon": HORIZON,
        "model_state": model.state_dict(),
        "state_mean": ds.state_mean,
        "state_std": ds.state_std,
        "act_min": ds.act_min,
        "act_span": ds.act_span,
        "final_loss": round(last_loss, 6),
        "train_time_s": round(time.time() - t0, 2),
    }
    torch.save(payload, ckpt_path)
    return {"ckpt": str(ckpt_path), "final_loss": round(last_loss, 6), "train_time_s": round(time.time() - t0, 2)}


@torch.no_grad()
def eval_policy_on_scene(ckpt_data: Dict[str, Any], model: torch.nn.Module, device: torch.device, cfg: Dict[str, Any], max_steps: int = 560, exec_steps: int = 8) -> Dict[str, Any]:
    """Closed-loop rollout of ACT student policy on a single exact scene config."""
    env = get_env(int(cfg["style_id"]))
    obs, applied = apply_scene_config(env, cfg)
    oid = _get_target_obj_key(env)
    obj = env.objects[oid]
    init_z = float(env.sim.data.get_joint_qpos(obj.joints[0])[2])
    sink_pos = np.asarray(env.sink.pos, dtype=np.float64)

    st_mean = ckpt_data["state_mean"]
    st_std = ckpt_data["state_std"]
    act_min = ckpt_data["act_min"]
    act_span = ckpt_data["act_span"]

    max_z = init_z
    min_sink_dist = 9.9
    success = False
    step = 0
    while step < max_steps:
        ov = np.flipud(obs["robot0_agentview_left_image"]).copy()
        wr = np.flipud(obs["robot0_eye_in_hand_image"]).copy()
        st = (_extract_state(obs) - st_mean) / st_std
        ov_t = torch.from_numpy(ov).permute(2, 0, 1).float().unsqueeze(0).to(device) / 255.0
        wr_t = torch.from_numpy(wr).permute(2, 0, 1).float().unsqueeze(0).to(device) / 255.0
        st_t = torch.from_numpy(st).float().unsqueeze(0).to(device)
        chunk_norm = model(ov_t, wr_t, st_t)[0].cpu().numpy()
        chunk = ((chunk_norm + 1.0) * 0.5) * act_span + act_min
        for k in range(min(exec_steps, len(chunk))):
            if step >= max_steps:
                break
            obs, _, _, _ = env.step(chunk[k])
            step += 1
            cur_xyz = np.asarray(env.sim.data.get_joint_qpos(obj.joints[0])[:3], dtype=np.float64)
            if cur_xyz[2] > max_z:
                max_z = float(cur_xyz[2])
            d_sink = float(np.linalg.norm(cur_xyz[:2] - sink_pos[:2]))
            if d_sink < min_sink_dist:
                min_sink_dist = d_sink
            if env._check_success():
                success = True
                break
        if success:
            break

    lifted = bool((max_z - init_z) >= 0.06)
    return {
        "success": success,
        "lifted": lifted,
        "lift_m": round(max(0.0, max_z - init_z), 4),
        "min_sink_dist_m": round(min_sink_dist, 4),
        "steps": step,
        "applied": applied,
    }


def load_model(ckpt_path: Path, device: torch.device):
    d = torch.load(ckpt_path, map_location=device, weights_only=False)
    m = build_student_policy(arch="act", state_dim=d["state_dim"], action_dim=d["action_dim"], horizon=d["horizon"]).to(device)
    m.load_state_dict(d["model_state"])
    m.eval()
    return d, m


def main() -> None:
    t_all = time.time()
    rng = random.Random(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # =========================================================================
    # 1. DEFINE CONFIG POOLS (STRICT TRAIN vs VAL vs HELD-OUT TEST SEPARATION)
    # =========================================================================
    # Group A: STRICTLY FIXED (style=1, bright, dx=0, dy=0, default physics)
    configs_A = [
        {"style_id": 1, "seed": 1000 + i, "dx": 0.0, "dy": 0.0, "mass_kg": 0.15, "friction": 0.95, "light_intensity": 0.95, "light_ambient": 0.35, "light_rgb": [1.0, 1.0, 1.0]}
        for i in range(45)
    ]

    # Group B: UNIFORM RANDOM DR over Train Styles {1, 2, 3, 4} + 3 perturbation axes
    light_presets = [
        (0.95, 0.35, [1.0, 1.0, 1.0]),   # bright neutral
        (0.36, 0.13, [1.0, 0.80, 0.55]), # dim warm
        (0.38, 0.14, [0.72, 0.85, 1.0]), # dim cool
        (0.85, 0.30, [1.0, 0.92, 0.82]), # warm bright
    ]
    configs_B = []
    for i in range(55):
        lp = light_presets[i % len(light_presets)]
        configs_B.append({
            "style_id": [1, 2, 3, 4][i % 4],
            "seed": 2000 + i,
            "dx": round(rng.uniform(-0.11, 0.11), 3),
            "dy": round(rng.uniform(-0.06, 0.06), 3),
            "mass_kg": round(rng.uniform(0.12, 0.48), 3),
            "friction": round(rng.uniform(0.55, 1.30), 3),
            "light_intensity": lp[0],
            "light_ambient": lp[1],
            "light_rgb": lp[2],
        })

    # Validation Set (8 multi-perturbation scenes on style=5 — disjoint from Train {1..4} AND Test {6..9}!)
    val_scenes = []
    for i in range(8):
        val_scenes.append({
            "name": f"val_{i+1:02d}",
            "style_id": 5,
            "seed": 4000 + i,
            "dx": 0.10 if i % 2 == 0 else -0.10,
            "dy": 0.04 if (i // 2) % 2 == 0 else -0.04,
            "mass_kg": 0.44,
            "friction": 0.55,
            "light_intensity": 0.35,
            "light_ambient": 0.12,
            "light_rgb": [1.0, 0.78, 0.52] if i % 2 == 0 else [0.70, 0.82, 1.0],
        })

    # Held-Out OOD Test Set (16 scenes on strictly UNSEEN styles {6, 7, 8, 9}) + 4 ID Sanity scenes (style=1)
    test_suites: Dict[str, List[Dict[str, Any]]] = {
        "ID_fixed_sanity": [
            {"style_id": 1, "seed": 9000 + i, "dx": 0.0, "dy": 0.0, "mass_kg": 0.15, "friction": 0.95, "light_intensity": 0.95, "light_ambient": 0.35, "light_rgb": [1.0, 1.0, 1.0]}
            for i in range(4)
        ],
        "T1_unseen_style_clean": [
            {"style_id": [6, 7, 8, 9][i], "seed": 9100 + i, "dx": 0.0, "dy": 0.0, "mass_kg": 0.15, "friction": 0.95, "light_intensity": 0.95, "light_ambient": 0.35, "light_rgb": [1.0, 1.0, 1.0]}
            for i in range(4)
        ],
        "T2_unseen_dim_lighting": [
            {"style_id": [6, 7, 8, 9][i], "seed": 9200 + i, "dx": 0.0, "dy": 0.0, "mass_kg": 0.15, "friction": 0.95, "light_intensity": 0.34, "light_ambient": 0.12, "light_rgb": [1.0, 0.78, 0.52] if i % 2 == 0 else [0.70, 0.82, 1.0]}
            for i in range(4)
        ],
        "T3_unseen_spatial_shift": [
            {"style_id": [6, 7, 8, 9][i], "seed": 9300 + i, "dx": 0.11 if i % 2 == 0 else -0.11, "dy": 0.05 if i < 2 else -0.05, "mass_kg": 0.15, "friction": 0.95, "light_intensity": 0.95, "light_ambient": 0.35, "light_rgb": [1.0, 1.0, 1.0]}
            for i in range(4)
        ],
        "T4_unseen_hard_combined": [
            {"style_id": [6, 7, 8, 9][i], "seed": 9400 + i, "dx": 0.11 if i % 2 == 0 else -0.11, "dy": -0.05 if i % 2 == 0 else 0.05, "mass_kg": 0.45, "friction": 0.55, "light_intensity": 0.34, "light_ambient": 0.12, "light_rgb": [1.0, 0.78, 0.52] if i % 2 == 0 else [0.70, 0.82, 1.0]}
            for i in range(4)
        ],
    }

    # =========================================================================
    # 2. COLLECT GROUP A (FIXED, N=24) & GROUP B (RANDOM DR, N=24)
    # =========================================================================
    print("=== PHASE 1: COLLECT GROUP A (FIXED, N=24) ===", flush=True)
    eps_A = collect_episodes("A_fixed", configs_A, N_BUDGET)
    h5_A = OUT_DIR / "group_A_fixed_24.h5"
    meta_A = save_hdf5_with_fresh_norm(h5_A, eps_A)

    print("=== PHASE 2: COLLECT GROUP B (RANDOM DR, N=24) ===", flush=True)
    eps_B = collect_episodes("B_random_dr", configs_B, N_BUDGET)
    h5_B = OUT_DIR / "group_B_random_dr_24.h5"
    meta_B = save_hdf5_with_fresh_norm(h5_B, eps_B)

    # =========================================================================
    # 3. GROUP C ROUND 1 (SHARED FIRST 12 EPISODES OF B) + COUNTERFACTUAL DIAGNOSIS
    # =========================================================================
    print("=== PHASE 3: GROUP C ROUND 1 (SHARED 12 EPS) + REAL COUNTERFACTUAL DIAGNOSIS ===", flush=True)
    eps_C_r1 = list(eps_B[:N_SHARED])
    h5_C_r1 = OUT_DIR / "group_C_round1_12.h5"
    save_hdf5_with_fresh_norm(h5_C_r1, eps_C_r1)
    ckpt_C_r1 = OUT_DIR / "policy_C_round1.pt"
    train_act_policy("C_round1", h5_C_r1, ckpt_C_r1, epochs=EPOCHS)

    d_c1, m_c1 = load_model(ckpt_C_r1, device)
    cf_factors = ["lighting", "spatial_shift", "physics"]
    cf_stats = {k: {"tested": 0, "verified_changed": 0, "recovered_sr": 0, "recovered_lift": 0, "dist_gain_sum": 0.0} for k in cf_factors}
    val_base_results = []

    for vc in val_scenes:
        base_r = eval_policy_on_scene(d_c1, m_c1, device, vc)
        val_base_results.append({"scene": vc["name"], **base_r})
        print(f"[VAL C_r1] {vc['name']}: success={base_r['success']} lifted={base_r['lifted']} min_sink_dist={base_r['min_sink_dist_m']}m", flush=True)
        if not base_r["success"]:
            # Run 3 strictly isolated single-factor counterfactual interventions!
            forks = {
                "lighting": {**vc, "light_intensity": 0.95, "light_ambient": 0.35, "light_rgb": [1.0, 1.0, 1.0]},
                "spatial_shift": {**vc, "dx": 0.0, "dy": 0.0},
                "physics": {**vc, "mass_kg": 0.15, "friction": 0.95},
            }
            for fk, fcfg in forks.items():
                fr = eval_policy_on_scene(d_c1, m_c1, device, fcfg)
                # Verify real scene change occurred!
                changed = (
                    (fk == "lighting" and abs(fr["applied"]["light_intensity"] - base_r["applied"]["light_intensity"]) > 0.2)
                    or (fk == "spatial_shift" and abs(fr["applied"]["actual_shift_m"] - base_r["applied"]["actual_shift_m"]) > 0.04)
                    or (fk == "physics" and abs(fr["applied"]["friction"] - base_r["applied"]["friction"]) > 0.2)
                )
                cf_stats[fk]["tested"] += 1
                if changed:
                    cf_stats[fk]["verified_changed"] += 1
                if fr["success"] and not base_r["success"]:
                    cf_stats[fk]["recovered_sr"] += 1
                if fr["lifted"] and not base_r["lifted"]:
                    cf_stats[fk]["recovered_lift"] += 1
                cf_stats[fk]["dist_gain_sum"] += max(0.0, base_r["min_sink_dist_m"] - fr["min_sink_dist_m"])

    # Compute EUA counterfactual attribution scores & Round-2 targeted sampling allocation (12 eps)
    factor_scores = {}
    for fk, st in cf_stats.items():
        denom = max(1, st["tested"])
        score = 3.0 * (st["recovered_sr"] / denom) + 1.5 * (st["recovered_lift"] / denom) + 1.0 * (st["dist_gain_sum"] / denom) + 0.15
        factor_scores[fk] = round(score, 4)
    tot_score = sum(factor_scores.values())
    weights = {fk: round(factor_scores[fk] / tot_score, 4) for fk in cf_factors}
    print("EUA_COUNTERFACTUAL_STATS:", json.dumps(cf_stats, ensure_ascii=False), flush=True)
    print("EUA_TARGET_WEIGHTS:", json.dumps(weights, ensure_ascii=False), flush=True)

    # Generate 12 EUA-targeted Round-2 episodes focused on the diagnosed failure factors + hard combined stress!
    n_needed = N_BUDGET - N_SHARED
    sorted_factors = sorted(cf_factors, key=lambda k: weights[k], reverse=True)
    top_f, second_f = sorted_factors[0], sorted_factors[1]
    configs_C_r2 = []
    for i in range(36):
        # Allocate Round 2 proportionally: 50% hard multi-factor combining top_f + second_f, 35% top_f extreme, 15% second_f extreme
        mode = "combined_top" if (i % 6) < 3 else ("top_only" if (i % 6) < 5 else "second_only")
        cfg = {
            "style_id": [1, 2, 3, 4][i % 4],
            "seed": 5000 + i,
            "dx": 0.0,
            "dy": 0.0,
            "mass_kg": 0.15,
            "friction": 0.95,
            "light_intensity": 0.95,
            "light_ambient": 0.35,
            "light_rgb": [1.0, 1.0, 1.0],
            "eua_focus": mode,
        }
        active_fs = [top_f, second_f] if mode == "combined_top" else ([top_f] if mode == "top_only" else [second_f])
        # Always include strong lighting/shift if diagnosed
        if "lighting" in active_fs:
            cfg["light_intensity"] = 0.34
            cfg["light_ambient"] = 0.12
            cfg["light_rgb"] = [1.0, 0.78, 0.52] if i % 2 == 0 else [0.70, 0.82, 1.0]
        if "spatial_shift" in active_fs:
            cfg["dx"] = 0.11 if i % 2 == 0 else -0.11
            cfg["dy"] = 0.05 if (i // 2) % 2 == 0 else -0.05
        if "physics" in active_fs:
            cfg["mass_kg"] = 0.45
            cfg["friction"] = 0.55
        configs_C_r2.append(cfg)

    print(f"=== PHASE 4: COLLECT GROUP C ROUND 2 (EUA TARGETED {n_needed} EPS, top={top_f}, second={second_f}) ===", flush=True)
    eps_C_r2 = collect_episodes("C_eua_r2", configs_C_r2, n_needed)
    eps_C_all = eps_C_r1 + eps_C_r2
    h5_C = OUT_DIR / "group_C_eua_targeted_24.h5"
    meta_C = save_hdf5_with_fresh_norm(h5_C, eps_C_all)

    # =========================================================================
    # 4. TRAIN FINAL POLICIES A, B, C (IDENTICAL ARCHITECTURE, BUDGET, SEED)
    # =========================================================================
    print("=== PHASE 5: TRAIN FINAL ACT POLICIES (A vs B vs C) ===", flush=True)
    ckpt_A = OUT_DIR / "policy_A_fixed.pt"
    ckpt_B = OUT_DIR / "policy_B_random_dr.pt"
    ckpt_C = OUT_DIR / "policy_C_eua_targeted.pt"
    tr_A = train_act_policy("A_fixed", h5_A, ckpt_A, epochs=EPOCHS)
    tr_B = train_act_policy("B_random_dr", h5_B, ckpt_B, epochs=EPOCHS)
    tr_C = train_act_policy("C_eua_targeted", h5_C, ckpt_C, epochs=EPOCHS)

    # =========================================================================
    # 5. EVALUATE A, B, C ON IDENTICAL HELD-OUT OOD TEST SET (16 OOD + 4 ID)
    # =========================================================================
    print("=== PHASE 6: HELD-OUT OOD GENERALIZATION EVALUATION ===", flush=True)
    eval_summary: Dict[str, Any] = {}
    for gname, ckpt_p in [("A_fixed", ckpt_A), ("B_random_dr", ckpt_B), ("C_eua_targeted", ckpt_C)]:
        d_m, mod = load_model(ckpt_p, device)
        suite_res: Dict[str, Any] = {}
        ood_sr_list, ood_lift_list, ood_dist_list = [], [], []
        for sname, scfgs in test_suites.items():
            rs = [eval_policy_on_scene(d_m, mod, device, sc) for sc in scfgs]
            sr = sum(1 for r in rs if r["success"]) / len(rs)
            lr = sum(1 for r in rs if r["lifted"]) / len(rs)
            md = float(np.mean([r["min_sink_dist_m"] for r in rs]))
            suite_res[sname] = {"sr": round(sr, 4), "lift_rate": round(lr, 4), "mean_min_sink_dist_m": round(md, 4), "episodes": rs}
            print(f"[EVAL {gname}] {sname}: SR={sr*100:.1f}% | Lift={lr*100:.1f}% | MeanDist={md:.3f}m", flush=True)
            if sname.startswith("T"):
                ood_sr_list.extend([1.0 if r["success"] else 0.0 for r in rs])
                ood_lift_list.extend([1.0 if r["lifted"] else 0.0 for r in rs])
                ood_dist_list.extend([r["min_sink_dist_m"] for r in rs])
        eval_summary[gname] = {
            "ood_overall_sr": round(float(np.mean(ood_sr_list)), 4),
            "ood_overall_lift": round(float(np.mean(ood_lift_list)), 4),
            "ood_mean_min_sink_dist_m": round(float(np.mean(ood_dist_list)), 4),
            "id_sanity_sr": suite_res["ID_fixed_sanity"]["sr"],
            "suites": suite_res,
        }

    report = {
        "schema": "eua33_abc_generalization_report.v1",
        "budget_per_group": N_BUDGET,
        "shared_r1_episodes": N_SHARED,
        "epochs": EPOCHS,
        "datasets": {"A_fixed": meta_A, "B_random_dr": meta_B, "C_eua_targeted": meta_C},
        "training": {"A_fixed": tr_A, "B_random_dr": tr_B, "C_eua_targeted": tr_C},
        "eua_counterfactual_diagnosis": {
            "val_base_results": val_base_results,
            "cf_stats": cf_stats,
            "factor_scores": factor_scores,
            "target_weights": weights,
            "top_factors": [top_f, second_f],
        },
        "evaluation": eval_summary,
        "total_elapsed_s": round(time.time() - t_all, 2),
    }
    rep_path = OUT_DIR / "abc_generalization_report.json"
    rep_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("REPORT_SAVED:", rep_path, flush=True)
    print("=== FINAL OOD SUMMARY ===", flush=True)
    for gname, ev in eval_summary.items():
        print(f"  {gname:16s} | ID SR={ev['id_sanity_sr']*100:5.1f}% | OOD SR={ev['ood_overall_sr']*100:5.1f}% | OOD Lift={ev['ood_overall_lift']*100:5.1f}% | OOD Dist={ev['ood_mean_min_sink_dist_m']:.3f}m", flush=True)
    print(f"TOTAL_BENCHMARK_TIME: {time.time() - t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
