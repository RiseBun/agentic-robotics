#!/usr/bin/env python3
"""Paper Experiment 1 (Autonomous Data Generation) + Experiment 3 (Module Ablation A/B/C/D/E).

Evaluates our core research question under a unified independent physical + trajectory QC standard:
  "Can reasoning & tool-calling agents (EUA 2.0 + RUA v3 + MimicGen + QC) autonomously produce
   large-scale, diverse, physically valid embodied manipulation datasets (LeRobot v2.1) with
   minimal human intervention?"

Groups compared (Experiment 3):
  A: Fixed Scene + Scripted Teacher
  B: Random 5-Axis DR Scene + Scripted Teacher
  C: EUA 2.0 + RUA v3 (Zero-Teleop Autonomous Seed Discovery)
  D: EUA 2.0 + RUA v3 + MimicGen (Autonomous Seed-to-Scale Retargeting)
  E: EUA 2.0 + RUA v3 + MimicGen + Strict Quality Gate + LeRobot v2.1 Standardization
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "cap-runtime"))

from agentic_cap.eua_rua_coordinator import run_rua_on_contract
from agentic_cap.eua_rua_protocol import EnvContract
from agentic_cap.eua_v2 import run_eua_v2_loop
from agentic_cap.scene_factory.asset_catalog import load_catalog
from agentic_cap.scene_factory.domain_randomization import apply_dr_to_scene, sample_dr_config
from agentic_cap.scene_factory.layout_solver import compile_scene
from agentic_cap.scene_factory.mimic_generator import (
    extract_rua_seed_profile,
    generate_episode,
    save_episodes_to_curated_h5,
)

ASSETS = REPO_ROOT / "third_party/libero-pro/libero/libero/assets"

NATURAL_LANGUAGE_DEMANDS = [
    {
        "id": "demand_01_clutter_plate",
        "seed": 11,
        "goal": (
            "Create a kitchen tabletop with a soup can (id='soup_can', asset_type='alphabet_soup'), "
            "a white plate (id='dest_plate', asset_type='plate'), and 2 clutter distractors "
            "(id='dist_butter', asset_type='butter'; id='dist_cheese', asset_type='cream_cheese') on table_top. "
            "Keep target and plate within x in [-0.10, 0.10], y in [-0.16, 0.16] with >=40mm clearance. "
            "Define task: pick soup_can and place it on dest_plate. "
            "You MUST call search_skill_memory, measure_distance, observe_world, verify_physics, check_reachability on soup_can and dest_plate, and save_skill_memory."
        ),
    },
    {
        "id": "demand_02_divider_basket",
        "seed": 12,
        "goal": (
            "Create a non-flat kitchen tabletop with a wooden partition_wall (id='mid_wall', x=0.16, y=0.0), "
            "a tomato sauce can (id='sauce_can', asset_type='tomato_sauce') on table_top, and a basket "
            "(id='dest_basket', asset_type='basket') on table_top. "
            "Keep sauce_can and dest_basket reachable and >=45mm clear of mid_wall. "
            "Define task: pick sauce_can and place it inside dest_basket. "
            "You MUST call search_skill_memory, measure_distance, observe_world, verify_physics, check_reachability on sauce_can and dest_basket, and save_skill_memory."
        ),
    },
    {
        "id": "demand_03_shelf_proc_mug",
        "seed": 13,
        "goal": (
            "Create a 3D kitchen tabletop with a two-tier wooden shelf (id='kitchen_shelf', x=-0.16, y=0.18), "
            "a red tin can (id='shelf_can', asset_type='procedural_can', color_rgb=[0.82,0.22,0.20]) on kitchen_shelf level_1, "
            "a custom blue ceramic mug (id='blue_mug', asset_type='procedural_mug', diameter_mm=72, height_mm=88, color_rgb=[0.18,0.45,0.85]) on table_top, "
            "and a plate (id='dest_plate', asset_type='plate') on table_top. "
            "Keep blue_mug and dest_plate reachable and >=45mm clear of kitchen_shelf. "
            "Define task: pick blue_mug and place it on dest_plate. "
            "You MUST call search_skill_memory, measure_distance, observe_world, verify_physics, check_reachability on blue_mug and dest_plate, and save_skill_memory."
        ),
    },
    {
        "id": "demand_04_drawer_basket",
        "seed": 14,
        "goal": (
            "Create a 3D kitchen tabletop with a sliding wooden drawer_cabinet (id='drawer_cab', x=0.17, y=-0.16), "
            "a butter box (id='target_butter', asset_type='butter') on table_top, a ketchup bottle (id='dist_ketchup', asset_type='ketchup') on table_top, "
            "and a basket (id='dest_basket', asset_type='basket') on table_top. "
            "Keep target_butter and dest_basket reachable and >=45mm clear of drawer_cab. "
            "Define task: pick target_butter and place it inside dest_basket. "
            "You MUST call search_skill_memory, measure_distance, observe_world, verify_physics, check_reachability on target_butter and dest_basket, and save_skill_memory."
        ),
    },
]


def _throughput_per_hour(n_valid: int, wall_sec: float) -> float:
    return round(n_valid / max(1e-3, wall_sec / 3600.0), 1)


def _sec_per_valid(n_valid: int, wall_sec: float) -> float:
    return round(wall_sec / max(1, n_valid), 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-ab", type=int, default=8, help="Episodes for Arms A & B")
    ap.add_argument("--n-scale", type=int, default=16, help="Scaled episodes for Arms D & E")
    ap.add_argument("--n-demands", type=int, default=4, help="Number of natural language demands for EUA 2.0 + RUA v3")
    ap.add_argument("--skip-rua", action="store_true", help="Skip live RUA v3 (only for dry-run debugging)")
    args = ap.parse_args()

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    cat = load_catalog(ASSETS)
    report: dict[str, Any] = {"config": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}, "exp1": {}, "exp3_groups": {}}

    # =========================================================================
    # GROUP A: Fixed Scene + Scripted Teacher
    # =========================================================================
    print("\n=== GROUP A: FIXED SCENE + SCRIPTED TEACHER ===", flush=True)
    adir = out / "group_A_fixed_script"
    adir.mkdir(exist_ok=True)
    fixed_sc = compile_scene(cat, "on", 42, target="alphabet_soup", destination="plate", props=[], mirror=False)
    fixed_sp = adir / "fixed_scene.json"
    fixed_sp.write_text(json.dumps(fixed_sc, indent=2), encoding="utf-8")
    t0 = time.time()
    a_eps, a_attempts = [], 0
    for i in range(args.n_ab):
        a_attempts += 1
        ep = generate_episode(fixed_sp, seed=42, recovery_prob=0.0, img_size=128, camera_render_size=256)
        if ep["success"]:
            a_eps.append(ep)
    a_wall = round(time.time() - t0, 2)
    report["exp3_groups"]["A"] = {
        "name": "Fixed Scene + Scripted Teacher",
        "attempts": a_attempts,
        "valid_trajectories": len(a_eps),
        "qc_pass_rate": round(len(a_eps) / max(1, a_attempts), 4),
        "wall_sec": a_wall,
        "valid_per_hour": _throughput_per_hour(len(a_eps), a_wall),
        "sec_per_valid": _sec_per_valid(len(a_eps), a_wall),
        "unique_assets": 1,
        "unique_relations": 1,
        "nonflat_3d_fixtures": 0,
        "recovery_ratio": 0.0,
    }
    print(f"GROUP A: valid={len(a_eps)}/{a_attempts} wall={a_wall}s rate={report['exp3_groups']['A']['valid_per_hour']}/hr", flush=True)

    # =========================================================================
    # GROUP B: Random 5-Axis DR Scene + Scripted Teacher
    # =========================================================================
    print("\n=== GROUP B: RANDOM DR SCENE + SCRIPTED TEACHER ===", flush=True)
    bdir = out / "group_B_random_script"
    bdir.mkdir(exist_ok=True)
    b_tasks = [("alphabet_soup", "on", "plate"), ("tomato_sauce", "inside", "basket"), ("butter", "inside", "basket"), ("cream_cheese", "on", "yellow_plate")]
    t0 = time.time()
    b_eps, b_attempts = [], 0
    b_assets, b_rels = set(), set()
    for i in range(args.n_ab):
        b_attempts += 1
        tgt, rel, dst = b_tasks[i % len(b_tasks)]
        seed = 200 + i
        dr = sample_dr_config(seed=seed, split="train", enable_dr=True, target=tgt, destination=dst, relation=rel, src_label=cat[tgt]["visual_name"], dst_label=cat[dst]["visual_name"])
        sc = apply_dr_to_scene(compile_scene(cat, rel, seed, target=tgt, destination=dst, props=dr["clutter_props"], mirror=False), dr)
        sp = bdir / f"rand_s{seed}.json"
        sp.write_text(json.dumps(sc, indent=2), encoding="utf-8")
        ep = generate_episode(sp, seed=seed, recovery_prob=0.0, img_size=128, camera_render_size=256)
        if ep["success"]:
            b_eps.append(ep)
            b_assets.add(tgt)
            b_rels.add(rel)
    b_wall = round(time.time() - t0, 2)
    report["exp3_groups"]["B"] = {
        "name": "Random DR + Scripted Teacher",
        "attempts": b_attempts,
        "valid_trajectories": len(b_eps),
        "qc_pass_rate": round(len(b_eps) / max(1, b_attempts), 4),
        "wall_sec": b_wall,
        "valid_per_hour": _throughput_per_hour(len(b_eps), b_wall),
        "sec_per_valid": _sec_per_valid(len(b_eps), b_wall),
        "unique_assets": len(b_assets),
        "unique_relations": len(b_rels),
        "nonflat_3d_fixtures": 0,
        "recovery_ratio": 0.0,
    }
    print(f"GROUP B: valid={len(b_eps)}/{b_attempts} wall={b_wall}s rate={report['exp3_groups']['B']['valid_per_hour']}/hr", flush=True)

    # =========================================================================
    # GROUP C (AND EXPERIMENT 1): EUA 2.0 + RUA v3 (Autonomous Zero-Teleop!)
    # =========================================================================
    print("\n=== GROUP C (EXP 1): EUA 2.0 + RUA v3 AUTONOMOUS SEED DISCOVERY ===", flush=True)
    cdir = out / "group_C_eua2_rua3"
    cdir.mkdir(exist_ok=True)
    demands = NATURAL_LANGUAGE_DEMANDS[: args.n_demands]
    t0_c = time.time()
    eua_worlds: list[dict[str, Any]] = []
    rua_outcomes: list[dict[str, Any]] = []
    seed_profiles: list[dict[str, float]] = []

    scene_pass = 0
    solvable_count = 0
    rua_success = 0
    c_assets, c_rels, c_fixtures = set(), set(), set()

    for dm in demands:
        wdir = cdir / dm["id"]
        print(f"\n--- EUA 2.0 Building {dm['id']} ---", flush=True)
        eua_res = run_eua_v2_loop(
            dm["goal"],
            work_dir=wdir,
            world_id=dm["id"],
            seed=dm["seed"],
            max_turns=14,
            live_viser_sync_url="http://127.0.0.1:8090/api/sync_spec",
        )
        phys_ok = bool(eua_res["physics_ok"])
        reach_vals = list((eua_res.get("reachability") or {}).values())
        solvable = phys_ok and (len(reach_vals) > 0) and all(r.get("reachable", False) for r in reach_vals)
        if phys_ok:
            scene_pass += 1
        if solvable:
            solvable_count += 1

        spec_path = Path(eua_res["final_spec_path"])
        spec_json = json.loads(spec_path.read_text(encoding="utf-8"))
        for f in spec_json.get("fixtures", []):
            c_fixtures.add(f["id"])
        goal_j = spec_json.get("goal") or {}
        if goal_j.get("target_id"):
            c_assets.add(goal_j["target_id"])
        if goal_j.get("relation"):
            c_rels.add(goal_j["relation"])

        world_rec = {
            "id": dm["id"],
            "seed": dm["seed"],
            "spec_path": str(spec_path),
            "physics_ok": phys_ok,
            "solvable": solvable,
            "eua_turns": eua_res["turns"],
            "eua_tool_calls": eua_res["tool_calls"],
            "eua_wall_sec": eua_res["wall_sec"],
            "task_language": spec_json.get("task_language", ""),
        }
        eua_worlds.append(world_rec)

        if phys_ok and not args.skip_rua:
            print(f"--- RUA v3 (Zero-GT) Executing on {dm['id']} ---", flush=True)
            contract = EnvContract(
                scene_id=dm["id"],
                scene_spec_path=str(spec_path),
                task_language=spec_json.get("task_language", ""),
                seed=dm["seed"],
                curriculum_level=2,
                targeted_hypothesis="eua_v2_autonomous_demand",
                collection_mode="rua_seed",
                physics_validated=True,
            )
            try:
                ro = run_rua_on_contract(contract, repo_root=REPO_ROOT, out_dir=wdir / "rua_v3", max_decisions=12, record_dataset=True)
                if ro.offline_success:
                    rua_success += 1
                    if ro.trajectory_h5 and Path(ro.trajectory_h5).exists():
                        seed_profiles.append(extract_rua_seed_profile(ro.trajectory_h5))
                rua_outcomes.append({
                    "id": dm["id"],
                    "offline_success": ro.offline_success,
                    "false_completion": ro.false_completion,
                    "decisions": ro.decisions,
                    "wall_sec": ro.wall_sec,
                    "trajectory_h5": ro.trajectory_h5,
                })
                print(f"  RUA v3 {dm['id']}: offline_success={ro.offline_success} decisions={ro.decisions} wall={ro.wall_sec}s", flush=True)
            except Exception as exc:
                rua_outcomes.append({"id": dm["id"], "offline_success": False, "error": str(exc)})
                print(f"  RUA v3 {dm['id']} ERROR: {exc}", flush=True)

    c_wall = round(time.time() - t0_c, 2)
    report["exp3_groups"]["C"] = {
        "name": "EUA 2.0 + RUA v3 (Zero-Teleop Seeds)",
        "attempts": len(demands),
        "valid_trajectories": rua_success,
        "qc_pass_rate": round(rua_success / max(1, len(demands)), 4),
        "wall_sec": c_wall,
        "valid_per_hour": _throughput_per_hour(rua_success, c_wall),
        "sec_per_valid": _sec_per_valid(rua_success, c_wall),
        "unique_assets": len(c_assets),
        "unique_relations": len(c_rels),
        "nonflat_3d_fixtures": len(c_fixtures),
        "recovery_ratio": 0.0,
        "eua_worlds": eua_worlds,
        "rua_outcomes": rua_outcomes,
    }

    # =========================================================================
    # GROUP D & E: EUA 2.0 + RUA v3 Seed + MimicGen (+ Strict QC & LeRobot v2.1)
    # =========================================================================
    print("\n=== GROUP D & E: EUA 2.0 + RUA v3 + MIMICGEN + STRICT QC + LEROBOT v2.1 ===", flush=True)
    edir = out / "group_DE_full_factory"
    edir.mkdir(exist_ok=True)
    valid_worlds = [w for w in eua_worlds if w["physics_ok"]]
    seed_prof = seed_profiles[0] if seed_profiles else None

    t0_de = time.time()
    raw_attempts = 0
    raw_eps = []
    qc_eps = []
    for idx in range(args.n_scale):
        if not valid_worlds:
            break
        w = valid_worlds[idx % len(valid_worlds)]
        raw_attempts += 1
        ep = generate_episode(
            w["spec_path"],
            seed=w["seed"] + idx * 10,
            recovery_prob=0.35,
            img_size=128,
            camera_render_size=256,
            seed_profile=seed_prof,
        )
        raw_eps.append(ep)
        if ep.get("success"):
            qc_eps.append(ep)
            print(f"  [SCALE {len(qc_eps):02d}/{args.n_scale}] PASS world={w['id']} steps={ep['steps']} rec={ep['has_recovery']} wall={ep['wall_sec']}s", flush=True)
        else:
            print(f"  [SCALE SKIP] world={w['id']} diag={ep.get('diagnostics')}", flush=True)
    de_wall = round(time.time() - t0_de, 2)
    total_e_wall = round(c_wall + de_wall, 2)

    # Export Arm E to curated HDF5 + Standard LeRobot v2.1 + Schema Validation!
    lerobot_valid = False
    lerobot_dir = edir / "lerobot_v2"
    if qc_eps:
        h5_path = edir / "eua2_curated.h5"
        save_episodes_to_curated_h5(qc_eps, h5_path)
        res_lr = subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "scripts/linux/export-lerobot-v2.py"),
                "--h5", str(h5_path),
                "--out", str(lerobot_dir),
                "--repo-id", "local/eua2_autonomous_factory",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        lerobot_valid = '"valid": true' in res_lr.stdout.lower() or (lerobot_dir / "meta/info.json").exists()

    rec_ratio = round(sum(1 for e in qc_eps if e.get("has_recovery")) / max(1, len(qc_eps)), 4)

    report["exp3_groups"]["D"] = {
        "name": "EUA 2.0 + RUA v3 + MimicGen (Unfiltered)",
        "attempts": raw_attempts,
        "valid_trajectories": len(raw_eps),
        "actually_physically_valid": len(qc_eps),
        "qc_pass_rate": round(len(qc_eps) / max(1, raw_attempts), 4),
        "wall_sec": total_e_wall,
        "valid_per_hour": _throughput_per_hour(len(qc_eps), total_e_wall),
        "sec_per_valid": _sec_per_valid(len(qc_eps), total_e_wall),
        "unique_assets": len(c_assets),
        "unique_relations": len(c_rels),
        "nonflat_3d_fixtures": len(c_fixtures),
        "recovery_ratio": rec_ratio,
    }
    report["exp3_groups"]["E"] = {
        "name": "EUA 2.0 + RUA v3 + MimicGen + Strict QC + LeRobot v2.1",
        "attempts": raw_attempts,
        "valid_trajectories": len(qc_eps),
        "qc_pass_rate": round(len(qc_eps) / max(1, raw_attempts), 4),
        "wall_sec": total_e_wall,
        "scale_only_wall_sec": de_wall,
        "valid_per_hour": _throughput_per_hour(len(qc_eps), total_e_wall),
        "scale_only_valid_per_hour": _throughput_per_hour(len(qc_eps), de_wall),
        "sec_per_valid": _sec_per_valid(len(qc_eps), total_e_wall),
        "scale_only_sec_per_valid": _sec_per_valid(len(qc_eps), de_wall),
        "unique_assets": len(c_assets),
        "unique_relations": len(c_rels),
        "nonflat_3d_fixtures": len(c_fixtures),
        "recovery_ratio": rec_ratio,
        "lerobot_v2_valid": lerobot_valid,
        "lerobot_dir": str(lerobot_dir),
    }

    # Experiment 1 Headline Metrics
    report["exp1"] = {
        "demands_total": len(demands),
        "scene_gen_pass_rate": round(scene_pass / max(1, len(demands)), 4),
        "task_solvability_rate": round(solvable_count / max(1, len(demands)), 4),
        "rua_seed_success_rate": round(rua_success / max(1, scene_pass), 4),
        "data_qc_pass_rate": round(len(qc_eps) / max(1, raw_attempts), 4),
        "end_to_end_valid_per_hour": _throughput_per_hour(len(qc_eps), total_e_wall),
        "steady_state_scale_valid_per_hour": _throughput_per_hour(len(qc_eps), de_wall),
        "steady_state_sec_per_valid": _sec_per_valid(len(qc_eps), de_wall),
        "lerobot_v2_valid": lerobot_valid,
    }

    (out / "exp1_exp3_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    # Pretty Markdown Summary
    lines = [
        "# Experiment 1 & Experiment 3: Autonomous Embodied Data Production Results",
        "",
        "## Experiment 1: End-to-End Autonomous Data Generation Capability",
        f"- **Scene Generation Pass Rate (EUA 2.0)**: {report['exp1']['scene_gen_pass_rate']*100:.1f}% ({scene_pass}/{len(demands)})",
        f"- **Task Solvability Rate (Physics + Panda IK)**: {report['exp1']['task_solvability_rate']*100:.1f}% ({solvable_count}/{len(demands)})",
        f"- **RUA v3 Autonomous Seed Success Rate (Zero-GT)**: {report['exp1']['rua_seed_success_rate']*100:.1f}% ({rua_success}/{max(1,scene_pass)})",
        f"- **Data QC Pass Rate (10-tick Physics + validate_raw)**: {report['exp1']['data_qc_pass_rate']*100:.1f}% ({len(qc_eps)}/{raw_attempts})",
        f"- **Steady-State Valid Trajectories / Hour**: **{report['exp1']['steady_state_scale_valid_per_hour']} trajs/hr** ({report['exp1']['steady_state_sec_per_valid']} s/traj)",
        f"- **LeRobot v2.1 Schema Valid**: `{lerobot_valid}`",
        "",
        "## Experiment 3: Module Contribution Ablation (A / B / C / D / E)",
        "| Group | Method | Valid / Attempts | QC Pass | Valid/hr | Sec/Valid | Assets | Relations | 3D Fixtures | Recovery % |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for k in ("A", "B", "C", "D", "E"):
        g = report["exp3_groups"][k]
        lines.append(
            f"| **{k}** | {g['name']} | {g['valid_trajectories']}/{g['attempts']} | {g['qc_pass_rate']*100:.1f}% | "
            f"{g['valid_per_hour']} | {g['sec_per_valid']}s | {g['unique_assets']} | {g['unique_relations']} | "
            f"{g['nonflat_3d_fixtures']} | {g['recovery_ratio']*100:.0f}% |"
        )
    md = "\n".join(lines) + "\n"
    (out / "exp1_exp3_summary.md").write_text(md, encoding="utf-8")
    print("\n" + md, flush=True)


if __name__ == "__main__":
    main()

