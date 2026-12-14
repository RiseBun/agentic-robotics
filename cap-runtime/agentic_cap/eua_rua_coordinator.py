"""EUA <-> RUA Dual-Agent Interaction Coordinator.

Orchestrates the full zero-privilege-leakage loop between:
  - EUA (Environment-Use Agent: local Qwen 27B + StatefulSceneEditor + Physics Critic + Counterfactual Forker)
  - RUA (Robot-Use Agent: live verified_v3 pilot with Qwen 27B + SAM3 + cuRobo, OR fast mimic_generator)
  - Independent Physics Verifier & PAIRED Regret Quadrant Classifier
"""
from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path
from typing import Any

from .eua_engine import create_counterfactual_forks, design_scene_with_critic_loop
from .eua_rua_protocol import (
    CausalAttributionReport,
    CounterfactualResult,
    EnvContract,
    ExecutionOutcome,
    classify_regret_quadrant,
)
from .scene_factory.mimic_generator import generate_episode

NODE_BIN = "/home/li/.local/share/agentic-robotics/tools/node/bin/node"


def run_rua_on_contract(
    contract: EnvContract,
    *,
    repo_root: str | Path,
    out_dir: str | Path,
    max_decisions: int = 12,
    record_dataset: bool = True,
) -> ExecutionOutcome:
    """Invoke live RUA v3 (`run-libero-pilot.mjs --mode verified_v3`) on an EUA-produced EnvContract.
    RUA receives ONLY the scene spec path (zero simulator ground truth in its public runtime!)."""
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


def run_mimic_teacher_on_contract(contract: EnvContract) -> ExecutionOutcome:
    """Fast teacher execution on an EUA-produced EnvContract (with active perturbation-recovery)."""
    ep = generate_episode(
        contract.scene_spec_path,
        seed=contract.seed,
        recovery_prob=contract.recovery_prob,
        img_size=128,
        camera_render_size=256,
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


def run_counterfactual_attribution(
    failed_contract: EnvContract,
    eval_fn,
    *,
    out_dir: str | Path,
    baseline_sr: float = 0.0,
) -> CausalAttributionReport:
    """Execute controlled single-factor counterfactual forks on a failed scene and rank causal factors."""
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
                base_success_rate=float(baseline_sr),
                fork_success_rate=fork_sr,
                causal_effect_delta=round(fork_sr - float(baseline_sr), 4),
            )
        )
    results.sort(key=lambda r: r.causal_effect_delta, reverse=True)
    top = results[0] if results else None
    dom_factor = top.factor if top and top.causal_effect_delta > 0 else "multi_factor_or_unidentified"
    dom_delta = top.causal_effect_delta if top else 0.0
    rec = (
        f"Target curriculum around dominant causal factor '{dom_factor}' (causal_delta=+{dom_delta:.2f})"
        if dom_delta > 0
        else "No single-factor fix recovered success; decompose into simpler curriculum level."
    )
    return CausalAttributionReport(
        failed_scene_id=failed_contract.scene_id,
        failed_scene_spec=failed_contract.scene_spec_path,
        baseline_sr=float(baseline_sr),
        interventions=results,
        dominant_causal_factor=dom_factor,
        dominant_causal_delta=dom_delta,
        recommended_action=rec,
    )
