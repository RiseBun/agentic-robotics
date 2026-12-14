#!/usr/bin/env python3
"""Sim2Real Data Factory v3 鈥?Controlled Data-Centric Generalization Ablation + LeRobot v2 Export.

Runs two experiments cleanly:
  1. Multi-Asset Diverse Showcase Generation -> Curated HDF5 -> Standard LeRobot v2.1 Export + Validation
  2. Controlled Data-Quality Ablation (Arm A: Naive No-DR No-Recovery vs Arm B: Full 5-Axis Visual DR
     + Physics Dynamics DR + Perturbation-Recovery Injection), training identical ACT+TE student policies
     on the exact same demo count, and evaluating both on strictly held-out unseen OOD test scenes
     (disjoint unseen table/wall textures + OOD table heights + OOD lighting/camera/friction/mass + unseen layouts).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "cap-runtime"))
sys.path.insert(0, str(REPO_ROOT / "scripts/linux"))

from agentic_cap.scene_factory.asset_catalog import load_catalog
from agentic_cap.scene_factory.domain_randomization import apply_dr_to_scene, sample_dr_config
from agentic_cap.scene_factory.layout_solver import compile_scene
from agentic_cap.scene_factory.mimic_generator import generate_episode, save_episodes_to_curated_h5

ASSETS = REPO_ROOT / "third_party/libero-pro/libero/libero/assets"

SHOWCASE_TASKS = [
    ("alphabet_soup", "on", "plate"),
    ("tomato_sauce", "inside", "basket"),
    ("butter", "inside", "basket"),
    ("orange_juice", "inside", "basket"),
    ("milk", "inside", "basket"),
    ("ketchup", "inside", "basket"),
    ("cream_cheese", "on", "yellow_plate"),
    ("porcelain_mug", "on", "plate"),
    ("alphabet_soup", "inside", "basket"),
    ("tomato_sauce", "on", "yellow_plate"),
]


def _generate_batch(
    cat: dict,
    tasks: list[tuple[str, str, str]],
    *,
    n_target: int,
    seed_start: int,
    split: str,
    enable_dr: bool,
    recovery_prob: float,
    spec_dir: Path,
    img_size: int = 128,
) -> tuple[list[dict], dict]:
    spec_dir.mkdir(parents=True, exist_ok=True)
    accepted: list[dict] = []
    attempts = 0
    seed = seed_start
    t0 = time.time()
    while len(accepted) < n_target and attempts < int(n_target * 2.2) + 10:
        target, rel, dest = tasks[attempts % len(tasks)]
        attempts += 1
        seed += 1
        try:
            dr = sample_dr_config(
                seed=seed,
                split=split,
                enable_dr=enable_dr,
                target=target,
                destination=dest,
                relation=rel,
                src_label=cat[target]["visual_name"],
                dst_label=cat[dest]["visual_name"],
            )
            sc = compile_scene(cat, rel, seed, target=target, destination=dest, props=dr["clutter_props"], mirror=False)
            sc = apply_dr_to_scene(sc, dr)
            sp = spec_dir / f"scene_{seed:04d}_{target}.json"
            sp.write_text(json.dumps(sc, indent=2), encoding="utf-8")
            ep = generate_episode(sp, seed=seed, recovery_prob=recovery_prob, img_size=img_size, camera_render_size=256)
            ep["spec_path"] = str(sp)
            if ep["success"]:
                accepted.append(ep)
                print(
                    f"  [{len(accepted):02d}/{n_target}] PASS seed={seed} {target:16s}->{dest:12s} "
                    f"steps={ep['steps']:3d} wall={ep['wall_sec']:4.2f}s rec={ep['has_recovery']} tz={ep['table_height']:.3f}",
                    flush=True,
                )
            else:
                print(f"  [SKIP] seed={seed} {target} diag={ep['diagnostics']}", flush=True)
        except Exception as exc:
            print(f"  [ERR ] seed={seed} {target}: {exc}", flush=True)
    stats = {
        "requested": n_target,
        "accepted": len(accepted),
        "attempts": attempts,
        "pass_rate": round(len(accepted) / max(1, attempts), 4),
        "wall_sec": round(time.time() - t0, 2),
        "sec_per_demo": round((time.time() - t0) / max(1, len(accepted)), 2),
        "recovery_demos": sum(1 for e in accepted if e["has_recovery"]),
    }
    return accepted, stats


def _make_gallery(episodes: list[dict], out_png: Path, cols: int = 4, max_items: int = 12) -> None:
    items = episodes[:max_items]
    if not items:
        return
    rows = (len(items) + cols - 1) // cols
    cell_w, cell_h = 256, 256
    canvas = Image.new("RGB", (cols * cell_w, rows * cell_h), (24, 24, 28))
    draw = ImageDraw.Draw(canvas)
    for idx, ep in enumerate(items):
        r, c = divmod(idx, cols)
        # First frame (agentview) upscaled cleanly
        img = Image.fromarray(ep["arrays"]["obs/agentview_rgb"][0]).resize((cell_w, cell_h), Image.Resampling.BILINEAR)
        canvas.paste(img, (c * cell_w, r * cell_h))
        label = f"{ep['target']} -> {ep['destination']} | z={ep['table_height']:.2f} | rec={int(ep['has_recovery'])}"
        draw.rectangle([c * cell_w, r * cell_h, (c + 1) * cell_w, r * cell_h + 22], fill=(0, 0, 0))
        draw.text((c * cell_w + 5, r * cell_h + 4), label[:38], fill=(240, 240, 240))
    canvas.save(out_png)


def _eval_ckpt_on_specs(ckpt: Path, specs: list[tuple[Path, int]], out_dir: Path, img_size: int = 128) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for idx, (sp, seed) in enumerate(specs):
        out_j = out_dir / f"eval_{idx:02d}_s{seed}.json"
        cmd = [
            sys.executable,
            str(REPO_ROOT / "scripts/linux/eval-student-policy.py"),
            "--ckpt", str(ckpt),
            "--suite", "scene_factory",
            "--v2s-scene", str(sp),
            "--seeds", str(seed),
            "--max-steps", "560",
            "--temporal-ensemble",
            "--img-size", str(img_size),
            "--out", str(out_j),
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
        d = json.loads(out_j.read_text(encoding="utf-8"))
        rows.extend(d["per_seed"])
    sr = sum(1 for r in rows if r["success"]) / max(1, len(rows))
    phases = {}
    for r in rows:
        p = r.get("diagnosis_phase", "unknown")
        phases[p] = phases.get(p, 0) + 1
    return {
        "n_eval": len(rows),
        "n_success": sum(1 for r in rows if r["success"]),
        "success_rate": round(sr, 4),
        "failure_phases": phases,
        "episodes": rows,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-ablation", type=int, default=28, help="Train demos per ablation arm")
    ap.add_argument("--n-eval", type=int, default=12, help="Strictly held-out unseen OOD test scenes")
    ap.add_argument("--n-showcase", type=int, default=30, help="Multi-asset showcase demos for LeRobot v2")
    ap.add_argument("--epochs", type=int, default=80)
    args = ap.parse_args()

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    cat = load_catalog(ASSETS)
    report: dict = {"config": vars(args)}
    report["config"]["out"] = str(out)

    # 1. Multi-Asset Diverse Showcase (10 assets x 5-Axis Visual DR + Physics DR + Recovery) -> LeRobot v2.1!
    print("=== [1/4] GENERATING MULTI-ASSET 5-AXIS DR + RECOVERY SHOWCASE ===", flush=True)
    show_eps, show_stats = _generate_batch(
        cat, SHOWCASE_TASKS, n_target=args.n_showcase, seed_start=1000,
        split="train", enable_dr=True, recovery_prob=0.45, spec_dir=out / "showcase/specs",
    )
    show_h5 = out / "showcase/showcase_curated.h5"
    show_h5_info = save_episodes_to_curated_h5(show_eps, show_h5)
    _make_gallery(show_eps, out / "showcase_gallery.png", cols=4, max_items=12)

    lerobot_dir = out / "lerobot_v2_dataset"
    subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts/linux/export-lerobot-v2.py"),
         "--h5", str(show_h5), "--out", str(lerobot_dir), "--fps", "20", "--validate"],
        check=True,
    )
    report["showcase"] = {**show_stats, **show_h5_info, "lerobot_dir": str(lerobot_dir)}

    # 2. Controlled Ablation Task: alphabet_soup -> plate (or akita_black_bowl -> plate)
    # Using alphabet_soup (upright HOPE can) -> plate so both arms test clean precision grasp + OOD transfer!
    ablation_task = [("alphabet_soup", "on", "plate")]

    print("=== [2/4] GENERATING ARM A (NAIVE: NO-DR, NO-RECOVERY) ===", flush=True)
    arm_a_eps, arm_a_stats = _generate_batch(
        cat, ablation_task, n_target=args.n_ablation, seed_start=2000,
        split="train", enable_dr=False, recovery_prob=0.0, spec_dir=out / "arm_a_naive/specs",
    )
    arm_a_h5 = out / "arm_a_naive/train.h5"
    save_episodes_to_curated_h5(arm_a_eps, arm_a_h5)

    print("=== [3/4] GENERATING ARM B (FULL SIM2REAL FACTORY v3: 5-AXIS DR + PHYSICS DR + 50% RECOVERY) ===", flush=True)
    arm_b_eps, arm_b_stats = _generate_batch(
        cat, ablation_task, n_target=args.n_ablation, seed_start=3000,
        split="train", enable_dr=True, recovery_prob=0.50, spec_dir=out / "arm_b_full_dr/specs",
    )
    arm_b_h5 = out / "arm_b_full_dr/train.h5"
    save_episodes_to_curated_h5(arm_b_eps, arm_b_h5)

    # Train identical ACT policies on Arm A and Arm B
    ckpt_a = out / "arm_a_naive/act_naive.pt"
    ckpt_b = out / "arm_b_full_dr/act_full_dr.pt"
    for name, h5p, ckpt in [("Arm A (Naive)", arm_a_h5, ckpt_a), ("Arm B (Full DR+Rec)", arm_b_h5, ckpt_b)]:
        print(f"  Training ACT on {name} ({args.epochs} epochs)...", flush=True)
        subprocess.run(
            [sys.executable, str(REPO_ROOT / "scripts/linux/train-student-policy.py"),
             "--dataset", str(h5p), "--out", str(ckpt), "--arch", "act",
             "--horizon", "16", "--epochs", str(args.epochs), "--batch-size", "64", "--seed", "42"],
            check=True,
        )

    # 3. Build Strictly Held-Out Unseen OOD Test Suite (disjoint textures + OOD heights + physics + lighting)
    print("=== [4/4] EVALUATING BOTH ARMS ON STRICTLY UNSEEN OOD HOLDOUTS ===", flush=True)
    ood_specs: list[tuple[Path, int]] = []
    ood_dir = out / "ood_holdout_specs"
    ood_dir.mkdir(parents=True, exist_ok=True)
    for i in range(args.n_eval):
        s = 9001 + i
        dr = sample_dr_config(
            seed=s, split="test", enable_dr=True,
            target="alphabet_soup", destination="plate", relation="on",
            src_label=cat["alphabet_soup"]["visual_name"], dst_label=cat["plate"]["visual_name"],
        )
        sc = compile_scene(cat, "on", s, target="alphabet_soup", destination="plate", props=dr["clutter_props"], mirror=False)
        sc = apply_dr_to_scene(sc, dr)
        sp = ood_dir / f"ood_test_{s}.json"
        sp.write_text(json.dumps(sc, indent=2), encoding="utf-8")
        ood_specs.append((sp, s))

    # Also build ID (in-distribution standard tabletop) test suite to check no degradation on ID!
    id_specs: list[tuple[Path, int]] = []
    id_dir = out / "id_holdout_specs"
    id_dir.mkdir(parents=True, exist_ok=True)
    for i in range(8):
        s = 8001 + i
        dr = sample_dr_config(
            seed=s, split="train", enable_dr=False,
            target="alphabet_soup", destination="plate", relation="on",
            src_label=cat["alphabet_soup"]["visual_name"], dst_label=cat["plate"]["visual_name"],
        )
        sc = compile_scene(cat, "on", s, target="alphabet_soup", destination="plate", props=dr["clutter_props"], mirror=False)
        sc = apply_dr_to_scene(sc, dr)
        sp = id_dir / f"id_test_{s}.json"
        sp.write_text(json.dumps(sc, indent=2), encoding="utf-8")
        id_specs.append((sp, s))

    eval_a_id = _eval_ckpt_on_specs(ckpt_a, id_specs, out / "eval/arm_a_id")
    eval_b_id = _eval_ckpt_on_specs(ckpt_b, id_specs, out / "eval/arm_b_id")
    eval_a_ood = _eval_ckpt_on_specs(ckpt_a, ood_specs, out / "eval/arm_a_ood")
    eval_b_ood = _eval_ckpt_on_specs(ckpt_b, ood_specs, out / "eval/arm_b_ood")

    report["ablation"] = {
        "arm_a_naive": {"gen": arm_a_stats, "id_eval": eval_a_id, "ood_eval": eval_a_ood},
        "arm_b_full_dr_rec": {"gen": arm_b_stats, "id_eval": eval_b_id, "ood_eval": eval_b_ood},
    }
    (out / "ablation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n================ FINAL ABLATION SUMMARY ================")
    print(f"  Arm A (Naive No-DR/No-Rec)   | ID SR = {eval_a_id['success_rate']*100:5.1f}% ({eval_a_id['n_success']}/{eval_a_id['n_eval']}) | Strictly Unseen OOD SR = {eval_a_ood['success_rate']*100:5.1f}% ({eval_a_ood['n_success']}/{eval_a_ood['n_eval']})")
    print(f"  Arm B (5-Axis+Phys DR + Rec) | ID SR = {eval_b_id['success_rate']*100:5.1f}% ({eval_b_id['n_success']}/{eval_b_id['n_eval']}) | Strictly Unseen OOD SR = {eval_b_ood['success_rate']*100:5.1f}% ({eval_b_ood['n_success']}/{eval_b_ood['n_eval']})")
    print("========================================================", flush=True)


if __name__ == "__main__":
    main()
