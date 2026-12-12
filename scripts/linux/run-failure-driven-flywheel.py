#!/usr/bin/env python3
"""Autonomous Middle-Loop Failure-Driven Data Flywheel Controller (P2+).

Closes the full Real2Sim -> Zero-Shot Teacher -> Agentic Curation -> Student Eval -> Failure-Driven
Targeted Sampling flywheel WITHOUT reading any privileged simulator object ground truth:
  1. Reads student evaluation diagnosis JSON (proprioceptive failure taxonomy & grasp/stall TCP coords)
  2. Estimates the failure blind-spot workspace region in TableArena world XY (using known robot base offset)
  3. Writes a targeted `scene_spec_targeted.json` with `randomization.target_xy_override`
  4. Invokes Zero-Shot RUA v3 (`run-libero-pilot.mjs`) to collect targeted blind-spot demos
  5. Merges + curates with non-privileged P1 curation policy (`build-curation-dataset.py`)
  6. Retrains student policy (ACT &/or Diffusion Policy) and evaluates on the exact same unseen test seeds
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = Path(__file__).resolve().parent
NODE_BIN = "/home/li/.local/share/agentic-robotics/tools/node/bin/node"


def _diagnose_blind_spot_world_box(diag: dict, scene_spec: dict) -> tuple[list[float], dict]:
    """Compute targeted world XY sampling box purely from failed rollout proprioception (zero GT!)."""
    goal_tid = (scene_spec.get("goal") or {}).get("target_id")
    base_xy = [0.0, -0.15]
    for obj in scene_spec.get("objects", []):
        if obj.get("id") == goal_tid:
            base_xy = [float(obj["world_xy"][0]), float(obj["world_xy"][1])]
            break
    jitter = float((scene_spec.get("randomization") or {}).get("pose_jitter_xy", 0.04))

    # Extract proprioceptive failure coordinates (robot_base -> TableArena world: x_w ≈ x_b - 0.64, y_w ≈ y_b)
    # Use known Panda base offset in TableArena (~ -0.56 m plus slight grasp-center offset)
    fail_pts = []
    for row in diag.get("per_seed", []):
        if row.get("success"):
            continue
        phase = row.get("diagnosis_phase", "")
        if phase in ("missed_grasp_or_stalled_low", "approached_without_closing_gripper"):
            pt = row.get("first_close_tcp_xy") or (row.get("final_tcp_xyz")[:2] if row.get("final_tcp_xyz") else None)
            if pt and len(pt) >= 2:
                # Map robot_base TCP xy into TableArena world coordinates (clamp around base_xy +/- jitter)
                xw = float(pt[0]) - 0.645
                yw = float(pt[1])
                fail_pts.append([xw, yw])

    if fail_pts:
        arr = np.asarray(fail_pts, dtype=np.float64)
        # Pad detected failure cluster by 1.5cm and clamp inside scene's valid randomization box
        x1 = float(np.clip(arr[:, 0].min() - 0.015, base_xy[0] - jitter, base_xy[0] + jitter))
        x2 = float(np.clip(arr[:, 0].max() + 0.015, base_xy[0] - jitter, base_xy[0] + jitter))
        y1 = float(np.clip(arr[:, 1].min() - 0.015, base_xy[1] - jitter, base_xy[1] + jitter))
        y2 = float(np.clip(arr[:, 1].max() + 0.015, base_xy[1] - jitter, base_xy[1] + jitter))
        # Ensure non-degenerate sampling box (at least 3.5cm wide)
        if x2 - x1 < 0.035:
            cx = 0.5 * (x1 + x2)
            x1, x2 = max(base_xy[0] - jitter, cx - 0.02), min(base_xy[0] + jitter, cx + 0.02)
        if y2 - y1 < 0.035:
            cy = 0.5 * (y1 + y2)
            y1, y2 = max(base_xy[1] - jitter, cy - 0.02), min(base_xy[1] + jitter, cy + 0.02)
    else:
        x1, x2 = base_xy[0] - jitter, base_xy[0] + jitter
        y1, y2 = base_xy[1] - jitter, base_xy[1] + jitter

    box = [round(x1, 4), round(x2, 4), round(y1, 4), round(y2, 4)]
    info = {
        "num_failed_grasp_rollouts": len(fail_pts),
        "target_object_id": goal_tid,
        "nominal_world_xy": base_xy,
        "targeted_world_box_x1x2y1y2": box,
    }
    return box, info


def _run(cmd: list[str], label: str):
    print(f"\n================ {label} ================", flush=True)
    p = subprocess.run(cmd, check=False)
    if p.returncode != 0:
        raise RuntimeError(f"{label} failed with exit code {p.returncode}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene-spec", required=True, help="Original Video2Sim scene_spec.json")
    ap.add_argument("--prev-eval", required=True, help="Previous student evaluation JSON")
    ap.add_argument("--existing-runs", nargs="+", required=True, help="Existing arm_verified_v3 run directories")
    ap.add_argument("--curation-policy", required=True, help="P1 curation_policy.json")
    ap.add_argument("--work-dir", required=True, help="Output directory for flywheel round")
    ap.add_argument("--collect-seed-range", default="21-32", help="Seed range for targeted RUA v3 collection")
    ap.add_argument("--eval-seeds", default="1,2,3,4,11,12,13,14,15,16")
    ap.add_argument("--train-seeds-seen", default="1,2,3,4,5,6,7,8,9,10")
    ap.add_argument("--max-steps", type=int, default=600)
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--also-diffusion", action="store_true")
    args = ap.parse_args()

    py = sys.executable
    work_dir = Path(args.work_dir).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)

    orig_spec_path = Path(args.scene_spec).resolve()
    orig_spec = json.loads(orig_spec_path.read_text(encoding="utf-8"))
    prev_diag = json.loads(Path(args.prev_eval).read_text(encoding="utf-8"))

    box, diag_info = _diagnose_blind_spot_world_box(prev_diag, orig_spec)
    print("\n=== FAILURE-DRIVEN BLIND-SPOT DIAGNOSIS ===")
    print(json.dumps(diag_info, indent=2))

    # Write targeted scene_spec.json (only changes randomization.target_xy_override; test eval still uses original scene_spec!)
    targeted_spec = json.loads(json.dumps(orig_spec))
    targeted_spec.setdefault("randomization", {})["target_xy_override"] = box
    targeted_spec_path = work_dir / "scene_spec_targeted.json"
    targeted_spec_path.write_text(json.dumps(targeted_spec, indent=2), encoding="utf-8")

    # 1. Targeted Zero-Shot RUA v3 Collection in diagnosed failure blind spot
    targeted_raw_dir = work_dir / "targeted_rua_raw"
    _run(
        [
            NODE_BIN, str(SCRIPTS_DIR / "run-libero-pilot.mjs"),
            "--mode", "verified_v3",
            "--v2s-scene", str(targeted_spec_path),
            "--seed-range", args.collect_seed_range,
            "--record-dataset",
            "--cam-res", "320x240",
            "--out", str(targeted_raw_dir),
        ],
        f"Collect Targeted Blind-Spot RUA v3 Demos ({args.collect_seed_range})",
    )

    # 2. Merge existing + targeted demos via P1 non-privileged curation
    all_runs = [*args.existing_runs, str(targeted_raw_dir / "arm_verified_v3")]
    curated_h5 = work_dir / "curated_flywheel_r1.h5"
    _run(
        [
            py, str(SCRIPTS_DIR / "build-curation-dataset.py"),
            "--runs", *all_runs,
            "--policy", args.curation_policy,
            "--out", str(curated_h5),
        ],
        "Build Merged & Curated Flywheel Dataset (R1)",
    )
    manifest = json.loads(curated_h5.with_suffix(".manifest.json").read_text(encoding="utf-8"))
    train_seeds_csv = ",".join(str(s) for s in manifest.get("train_seeds", []))

    # 3. Retrain ACT Student Policy on expanded curated dataset
    act_pt = work_dir / "act_flywheel_r1.pt"
    _run(
        [
            py, str(SCRIPTS_DIR / "train-student-policy.py"),
            "--dataset", str(curated_h5),
            "--out", str(act_pt),
            "--arch", "act",
            "--epochs", str(args.epochs),
            "--batch-size", "64",
            "--lr", "0.0003",
        ],
        f"Train ACT Student (Flywheel R1, {args.epochs} epochs)",
    )

    # 4. Evaluate on ORIGINAL (unmodified!) scene_spec across seen + strictly unseen seeds!
    act_eval_te = work_dir / "eval_act_flywheel_r1_te.json"
    _run(
        [
            py, str(SCRIPTS_DIR / "eval-student-policy.py"),
            "--ckpt", str(act_pt),
            "--v2s-scene", str(orig_spec_path),
            "--seeds", args.eval_seeds,
            "--train-seeds", train_seeds_csv,
            "--max-steps", str(args.max_steps),
            "--temporal-ensemble",
            "--ensemble-k", "0.05",
            "--out", str(act_eval_te),
        ],
        "Evaluate ACT Flywheel R1 (+TE) on Original Scene",
    )

    act_d = json.loads(act_eval_te.read_text(encoding="utf-8"))
    summary = {
        "blind_spot_diagnosis": diag_info,
        "prev_eval": {
            "demos": prev_diag.get("num_training_demos"),
            "overall_sr": prev_diag.get("success_rate"),
            "seen_sr": prev_diag.get("seen_success_rate"),
            "unseen_sr": prev_diag.get("unseen_success_rate"),
            "taxonomy": prev_diag.get("failure_taxonomy"),
        },
        "flywheel_r1_act_te": {
            "demos": manifest.get("num_demos"),
            "total_steps": manifest.get("total_steps"),
            "overall_sr": act_d.get("success_rate"),
            "seen_sr": act_d.get("seen_success_rate"),
            "unseen_sr": act_d.get("unseen_success_rate"),
            "avg_wall_sec": act_d.get("avg_wall_sec"),
            "taxonomy": act_d.get("failure_taxonomy"),
        },
    }

    if args.also_diffusion:
        diff_pt = work_dir / "diffusion_flywheel_r1.pt"
        _run(
            [
                py, str(SCRIPTS_DIR / "train-student-policy.py"),
                "--dataset", str(curated_h5),
                "--out", str(diff_pt),
                "--arch", "diffusion",
                "--epochs", str(args.epochs),
                "--batch-size", "64",
                "--lr", "0.0003",
            ],
            f"Train Diffusion Policy (Flywheel R1, {args.epochs} epochs)",
        )
        diff_eval = work_dir / "eval_diffusion_flywheel_r1.json"
        _run(
            [
                py, str(SCRIPTS_DIR / "eval-student-policy.py"),
                "--ckpt", str(diff_pt),
                "--v2s-scene", str(orig_spec_path),
                "--seeds", args.eval_seeds,
                "--train-seeds", train_seeds_csv,
                "--max-steps", str(args.max_steps),
                "--exec-horizon", "8",
                "--out", str(diff_eval),
            ],
            "Evaluate Diffusion Policy Flywheel R1 on Original Scene",
        )
        diff_d = json.loads(diff_eval.read_text(encoding="utf-8"))
        summary["flywheel_r1_diffusion"] = {
            "demos": manifest.get("num_demos"),
            "overall_sr": diff_d.get("success_rate"),
            "seen_sr": diff_d.get("seen_success_rate"),
            "unseen_sr": diff_d.get("unseen_success_rate"),
            "avg_wall_sec": diff_d.get("avg_wall_sec"),
            "taxonomy": diff_d.get("failure_taxonomy"),
        }

    (work_dir / "flywheel_summary_r1.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n================ FAILURE-DRIVEN FLYWHEEL SUMMARY ================")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
