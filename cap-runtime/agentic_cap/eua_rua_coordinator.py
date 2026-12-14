"""EUA <-> RUA Dual-Agent Interaction Coordinator.

Orchestrates the full zero-privilege-leakage loop between:
  - EUA (Environment-Use Agent: local Qwen 27B + StatefulSceneEditor + Physics Critic + Counterfactual Forker)
  - RUA (Robot-Use Agent: live verified_v3 pilot with Qwen 27B + SAM3 + cuRobo, OR fast mimic_generator)
  - REAL Student Policy (`ACT` / `Diffusion` checkpoint closed-loop rollout with temporal ensembling)
  - Independent Physics Verifier, REAL PAIRED Regret U(e) = P_teacher - P_student,
    and SAME-POLICY, SAME-BUDGET Physical Counterfactual Attribution!
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
from PIL import Image

from cap_harness.contracts import ArmCommand, RobotAction

from .eua_engine import create_counterfactual_forks
from .eua_rua_protocol import (
    CausalAttributionReport,
    CounterfactualResult,
    EnvContract,
    ExecutionOutcome,
    classify_regret_quadrant,
)
from .scene_factory.mimic_generator import generate_episode
from .video2sim_env import make_video2sim_adapter

NODE_BIN = "/home/li/.local/share/agentic-robotics/tools/node/bin/node"


def run_rua_on_contract(
    contract: EnvContract,
    *,
    repo_root: str | Path,
    out_dir: str | Path,
    max_decisions: int = 12,
    record_dataset: bool = True,
) -> ExecutionOutcome:
    """Invoke live RUA v3 (`run-libero-pilot.mjs --mode verified_v3`) on an EUA-produced EnvContract."""
    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    cmd = [
        NODE_BIN,
        str(Path(repo_root) / "scripts/linux/run-libero-pilot.mjs"),
        "--factory-scene", contract.scene_spec_path,
        "--mode", "verified_v3",
        "--seeds", str(contract.seed),
        "--max-decisions", str(max_decisions),
        "--out", str(out),
    ]
    if record_dataset:
        cmd.append("--record-dataset")
    subprocess.run(cmd, cwd=str(repo_root), check=True)
    arm = out / "arm_verified_v3"
    ep = json.loads((arm / f"ep_t0_s{contract.seed}.json").read_text(encoding="utf-8"))
    rec_h5 = arm / "runtime-records" / ep["episodeId"] / "demo_trajectory.h5"
    return ExecutionOutcome(
        scene_id=contract.scene_id,
        actor="rua_v3",
        seed=contract.seed,
        offline_success=bool(ep.get("offlineSuccess")),
        public_claimed_success=bool(ep.get("publicClaimedSuccess")),
        false_completion=bool(ep.get("falseCompletion")),
        steps=int(ep.get("steps", 0) or 0),
        wall_sec=round(time.time() - t0, 2),
        decisions=int(ep.get("decisions", 0) or 0),
        failure_phase="success" if ep.get("offlineSuccess") else str(ep.get("finalStatus", "failed")),
        trajectory_h5=str(rec_h5) if rec_h5.exists() else None,
        diagnostics={"episode_id": ep.get("episodeId"), "final_status": ep.get("finalStatus")},
    )


def run_mimic_teacher_on_contract(
    contract: EnvContract,
    *,
    step_callback: Callable[[Any], None] | None = None,
    callback_stride: int = 4,
) -> ExecutionOutcome:
    """Fast teacher execution on an EUA-produced EnvContract (with optional live Viser pose sync)."""
    ep = generate_episode(
        contract.scene_spec_path,
        seed=contract.seed,
        recovery_prob=contract.recovery_prob,
        img_size=128,
        camera_render_size=256,
        step_callback=step_callback,
        callback_stride=callback_stride,
    )
    return ExecutionOutcome(
        scene_id=contract.scene_id,
        actor="mimic_teacher",
        seed=contract.seed,
        offline_success=bool(ep["success"]),
        steps=int(ep["steps"]),
        wall_sec=float(ep["wall_sec"]),
        failure_phase="success" if ep["success"] else "failed_physics_gate",
        diagnostics=ep["diagnostics"],
    )


def _classify_student_failure_phase(
    success: bool, min_z: float, ever_closed: bool, lifted: bool, ever_reopened: bool
) -> str:
    if success:
        return "success"
    if min_z > 0.14:
        return "never_descended_to_workspace"
    if not ever_closed:
        return "approached_without_closing_gripper"
    if not lifted:
        return "missed_grasp_or_stalled_low"
    if not ever_reopened:
        return "carried_without_releasing"
    return "released_off_target_or_dropped"


def run_student_on_contract(
    contract: EnvContract,
    ckpt_path: str | Path,
    *,
    repo_root: str | Path,
    max_steps: int = 320,
    n_trials: int = 1,
    temporal_ensemble: bool = True,
    ensemble_k: float = 0.05,
    img_size: int = 128,
    step_callback: Callable[[Any], None] | None = None,
    callback_stride: int = 3,
) -> ExecutionOutcome:
    """Run REAL closed-loop ACT / Diffusion student policy on an EUA EnvContract.
    Measures real success rate across `n_trials` and streams live 3D poses via `step_callback`."""
    import torch

    scripts_dir = str(Path(repo_root).resolve() / "scripts/linux")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from student_policy import build_student_policy

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    horizon = int(ckpt["horizon"])
    model = build_student_policy(
        ckpt["arch"], state_dim=ckpt["state_dim"], action_dim=ckpt["action_dim"], horizon=horizon
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    state_mean = ckpt["state_mean"].astype(np.float32)
    state_std = ckpt["state_std"].astype(np.float32)
    act_min = ckpt["act_min"].astype(np.float32)
    act_span = ckpt["act_span"].astype(np.float32)

    t0 = time.time()
    n_trials = max(1, int(n_trials))
    trial_results = []

    adapter = make_video2sim_adapter(
        contract.scene_spec_path, camera_height=240, camera_width=320, horizon=max_steps + 40
    )
    try:
        for trial_i in range(n_trials):
            obs = adapter.reset("scene_factory:0", seed=int(contract.seed) + trial_i)
            env = adapter._env.env
            if step_callback is not None and trial_i == 0:
                step_callback(env)
            min_z = 9.0
            ever_closed = False
            lifted = False
            ever_reopened = False
            stable_steps = 0
            success = False
            steps_taken = 0
            history_chunks = []

            for step in range(max_steps):
                st = obs.robot_state
                qpos = np.asarray(st.joint_positions["primary"], dtype=np.float32)
                grip = float(st.gripper_positions["primary"])
                tcp = np.asarray(st.end_effector_poses["primary"].position, dtype=np.float32)
                min_z = min(min_z, float(tcp[2]))

                ov = np.asarray(
                    Image.fromarray(obs.cameras["agentview"].rgb).resize((img_size, img_size), Image.Resampling.BILINEAR),
                    dtype=np.float32,
                ) / 255.0
                wr = np.asarray(
                    Image.fromarray(obs.cameras["robot0_eye_in_hand"].rgb).resize((img_size, img_size), Image.Resampling.BILINEAR),
                    dtype=np.float32,
                ) / 255.0
                state_vec = np.concatenate([qpos, [grip], tcp]).astype(np.float32)
                state_norm = (state_vec - state_mean) / state_std
                with torch.no_grad():
                    pred_norm = model.predict_chunk(
                        torch.from_numpy(ov).permute(2, 0, 1).unsqueeze(0).to(device),
                        torch.from_numpy(wr).permute(2, 0, 1).unsqueeze(0).to(device),
                        torch.from_numpy(state_norm).unsqueeze(0).to(device),
                    )[0].cpu().numpy()
                pred_chunk = (pred_norm + 1.0) * 0.5 * act_span + act_min

                if temporal_ensemble:
                    history_chunks.append((step, pred_chunk))
                    history_chunks = [(s0, ch) for (s0, ch) in history_chunks if (step - s0) < horizon]
                    preds = np.stack([ch[step - s0] for (s0, ch) in history_chunks], axis=0)
                    ages = np.asarray([step - s0 for (s0, _) in history_chunks], dtype=np.float32)
                    w = np.exp(-ensemble_k * ages)
                    w /= w.sum()
                    act = (preds * w[:, None]).sum(axis=0)
                else:
                    act = pred_chunk[0]

                q_tgt = act[:7].astype(np.float64)
                g_cmd = 1.0 if float(act[7]) > 0.5 else 0.0
                if g_cmd < 0.5:
                    ever_closed = True
                if ever_closed and float(tcp[2]) > (min_z + 0.07):
                    lifted = True
                if lifted and g_cmd > 0.5:
                    ever_reopened = True

                res = adapter.step(
                    RobotAction(
                        arms={
                            "primary": ArmCommand(
                                mode="joint_position",
                                target=q_tgt,
                                gripper_position=g_cmd,
                                embodiment="libero",
                            )
                        }
                    )
                )
                obs = res.observation
                steps_taken = step + 1
                if step_callback is not None and trial_i == 0 and (steps_taken % max(1, int(callback_stride)) == 0):
                    step_callback(env)

                stable_steps = stable_steps + 1 if adapter.check_success() else 0
                if stable_steps >= 10:
                    success = True
                    break

            phase = _classify_student_failure_phase(success, min_z, ever_closed, lifted, ever_reopened)
            trial_results.append({"trial": trial_i, "success": success, "steps": steps_taken, "phase": phase})
    finally:
        adapter.close()

    sr = sum(1 for r in trial_results if r["success"]) / float(len(trial_results))
    avg_steps = int(round(sum(r["steps"] for r in trial_results) / float(len(trial_results))))
    dom_phase = trial_results[0]["phase"] if len(trial_results) == 1 else (
        "success" if sr >= 0.5 else next((r["phase"] for r in trial_results if not r["success"]), "failed")
    )
    return ExecutionOutcome(
        scene_id=contract.scene_id,
        actor=f"student_{ckpt['arch']}",
        seed=contract.seed,
        offline_success=(sr >= 0.5),
        steps=avg_steps,
        wall_sec=round(time.time() - t0, 2),
        failure_phase=dom_phase,
        diagnostics={
            "ckpt": str(ckpt_path),
            "arch": ckpt["arch"],
            "n_trials": n_trials,
            "success_rate": round(sr, 4),
            "trials": trial_results,
        },
    )


def run_counterfactual_attribution(
    failed_contract: EnvContract,
    eval_fn: Callable[[EnvContract], float],
    *,
    out_dir: str | Path,
    baseline_sr: float | None = None,
) -> CausalAttributionReport:
    """Execute controlled SAME-POLICY, SAME-BUDGET single-factor counterfactual forks.
    If `baseline_sr` is None, evaluates the EXACT SAME `eval_fn` on `failed_contract` first!"""
    measured_base_sr = float(eval_fn(failed_contract)) if baseline_sr is None else float(baseline_sr)
    forks = create_counterfactual_forks(failed_contract.scene_spec_path, out_dir)
    results: list[CounterfactualResult] = []
    for fk in forks:
        fork_contract = EnvContract(
            scene_id=f"{failed_contract.scene_id}_do_{fk['factor']}",
            scene_spec_path=fk["scene_spec_path"],
            task_language=failed_contract.task_language,
            seed=failed_contract.seed,
            curriculum_level=failed_contract.curriculum_level,
            targeted_hypothesis=f"counterfactual:{fk['factor']}",
            collection_mode=failed_contract.collection_mode,
            recovery_prob=0.0,
            physics_validated=True,
        )
        fork_sr = float(eval_fn(fork_contract))
        results.append(
            CounterfactualResult(
                factor=fk["factor"],
                intervention=fk["intervention"],
                fork_scene_spec=fk["scene_spec_path"],
                base_success_rate=round(measured_base_sr, 4),
                fork_success_rate=round(fork_sr, 4),
                causal_effect_delta=round(fork_sr - measured_base_sr, 4),
            )
        )
    results.sort(key=lambda r: r.causal_effect_delta, reverse=True)
    top = results[0] if results else None
    dom_factor = top.factor if top and top.causal_effect_delta > 0 else "no_single_factor_recovery"
    dom_delta = top.causal_effect_delta if top else 0.0
    rec = (
        f"Target curriculum around dominant causal factor '{dom_factor}' (delta=+{dom_delta:.2f} over measured base={measured_base_sr:.2f})"
        if dom_delta > 0
        else f"No single-factor fix improved over measured baseline SR={measured_base_sr:.2f}; decompose or add multi-factor demos."
    )
    return CausalAttributionReport(
        failed_scene_id=failed_contract.scene_id,
        failed_scene_spec=failed_contract.scene_spec_path,
        baseline_sr=round(measured_base_sr, 4),
        interventions=results,
        dominant_causal_factor=dom_factor,
        dominant_causal_delta=dom_delta,
        recommended_action=rec,
    )
