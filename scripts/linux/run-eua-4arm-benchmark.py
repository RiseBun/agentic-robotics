#!/usr/bin/env python3
"""Definitive 4-Arm Equal-Budget EUA Experiment (Arms A / B / C / D).

Compares four data-generation strategies under an IDENTICAL demo budget (default 200 demos),
IDENTICAL student policy architecture (ACT, bf16, horizon=16, exec_horizon=12),
IDENTICAL training budget, and IDENTICAL strictly held-out OOD test suite (24 unseen scenes
stratified across 4 orthogonal difficulty axes):

  Arm A (fixed)              : Canonical fixed tabletop scene (no DR, no clutter)
  Arm B (random_dr)          : Uniform random DR across all 4 difficulty axes
  Arm C (rule_curriculum)    : Iterative rule-based curriculum from validation failure stats
  Arm D (eua_counterfactual) : EUA autonomous analysis + same-policy physical counterfactual
                               experiments + Qwen 27B targeted generation

Honest resource accounting is logged for every arm: teacher attempts, pass rate,
data-gen wall time, training time, counterfactual eval count, and EUA LLM calls.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import random
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

import h5py
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "cap-runtime"))

from agentic_cap.scene_factory.asset_catalog import load_catalog
from agentic_cap.scene_factory.domain_randomization import apply_dr_to_scene, sample_dr_config
from agentic_cap.scene_factory.layout_solver import compile_scene
from agentic_cap.scene_factory.mimic_generator import generate_episode, save_episodes_to_curated_h5

ASSETS = REPO_ROOT / "third_party/libero-pro/libero/libero/assets"
AXES = ["axis_spatial", "axis_clutter", "axis_height_visual", "axis_physics_asset"]
AXIS_ASSETS = ["alphabet_soup", "tomato_sauce", "butter", "cream_cheese"]
CLUTTER_POOL = ["butter", "cream_cheese", "ketchup", "milk", "orange_juice", "tomato_sauce", "red_ramekin"]


def build_axis_scene_spec(
    cat: dict,
    axis: str,
    seed: int,
    split: str,
    *,
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compile a MuJoCo scene_spec.json controlled along one of the 4 orthogonal difficulty axes."""
    rng = random.Random(seed * 7919 + 13)
    ov = overrides or {}
    target = ov.get("target", "alphabet_soup")
    dest = ov.get("destination", "plate")
    rel = "on"

    if axis == "axis_physics_asset" and "target" not in ov:
        target = AXIS_ASSETS[seed % len(AXIS_ASSETS)]
        if target in ("butter", "cream_cheese") and (seed % 2 == 1):
            dest = "yellow_plate"

    props: list[str] = []
    if axis == "axis_clutter" and not ov.get("remove_clutter", False):
        n_clutter = int(ov.get("n_clutter", rng.choice([3, 4])))
        cands = [p for p in CLUTTER_POOL if p not in (target, dest)]
        rng.shuffle(cands)
        props = cands[:n_clutter]
    elif axis != "fixed" and not ov.get("remove_clutter", False):
        props = ["butter"] if target != "butter" else ["cream_cheese"]

    sc = compile_scene(cat, rel, seed, target=target, destination=dest, props=props, mirror=False)

    enable_visual_dr = (axis == "axis_height_visual") and not ov.get("normalize_height_visual", False)
    enable_phys_dr = (axis == "axis_physics_asset") and not ov.get("normalize_physics", False)

    dr = sample_dr_config(
        seed=seed,
        split=split,
        enable_dr=(enable_visual_dr or enable_phys_dr),
        target=target,
        destination=dest,
        relation=rel,
        src_label=cat[target]["visual_name"],
        dst_label=cat[dest]["visual_name"],
    )
    if not enable_visual_dr:
        # Keep canonical table height & lighting unless testing height/visual axis
        dr["table_height"] = 0.80
        dr["lighting_scale"] = 1.0
        dr["camera_jitter"] = [0.0, 0.0, 0.0]
        if split == "train":
            dr["table_texture"] = None
            dr["wall_texture"] = None
    if not enable_phys_dr:
        dr["physics_dr"] = {"friction_scale": 1.0, "mass_scale": 1.0, "action_delay_ticks": 0}

    sc = apply_dr_to_scene(sc, dr)
    sc["difficulty_axis"] = axis
    return sc


def _worker_gen_one(args: tuple[str, int, float, int]) -> dict[str, Any]:
    spec_path_str, seed, rec_prob, img_size = args
    try:
        ep = generate_episode(spec_path_str, seed=seed, recovery_prob=rec_prob, img_size=img_size, camera_render_size=256)
        ep["spec_path"] = spec_path_str
        return ep
    except Exception as exc:
        return {"success": False, "error": str(exc), "seed": seed, "spec_path": spec_path_str}


def generate_batch_parallel(
    cat: dict,
    axis_plan: list[str],
    *,
    seed_start: int,
    split: str,
    recovery_prob: float,
    spec_dir: Path,
    workers: int = 4,
    img_size: int = 128,
) -> tuple[list[dict], dict[str, Any]]:
    """Generate `len(axis_plan)` physically verified episodes in parallel across CPU workers."""
    spec_dir.mkdir(parents=True, exist_ok=True)
    n_target = len(axis_plan)
    accepted: list[dict] = []
    attempts = 0
    seed = seed_start
    t0 = time.time()

    pending_axes = list(axis_plan)
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
        while pending_axes and attempts < int(n_target * 2.5) + 16:
            batch_n = min(len(pending_axes), max(workers * 2, 8))
            wave_axes = pending_axes[:batch_n]
            jobs = []
            for ax in wave_axes:
                seed += 1
                attempts += 1
                try:
                    sc = build_axis_scene_spec(cat, ax, seed, split)
                    sp = spec_dir / f"s{seed:05d}_{ax}.json"
                    sp.write_text(json.dumps(sc, indent=2), encoding="utf-8")
                    jobs.append((ax, str(sp), seed))
                except Exception:
                    continue
            futs = [ex.submit(_worker_gen_one, (sp, s, recovery_prob, img_size)) for _, sp, s in jobs]
            failed_axes = []
            for (ax, _, s), fut in zip(jobs, futs):
                ep = fut.result()
                if ep.get("success"):
                    ep["difficulty_axis"] = ax
                    accepted.append(ep)
                else:
                    failed_axes.append(ax)
            pending_axes = failed_axes + pending_axes[batch_n:]
            print(
                f"  [GEN] accepted={len(accepted)}/{n_target} attempts={attempts} wall={time.time()-t0:.1f}s",
                flush=True,
            )

    stats = {
        "requested": n_target,
        "accepted": len(accepted),
        "attempts": attempts,
        "pass_rate": round(len(accepted) / max(1, attempts), 4),
        "wall_sec": round(time.time() - t0, 2),
        "sec_per_demo": round((time.time() - t0) / max(1, len(accepted)), 2),
    }
    return accepted[:n_target], stats


def append_or_save_h5(episodes: list[dict], h5_path: Path) -> int:
    """Save episodes into curated HDF5 (or merge if existing)."""
    if not h5_path.exists():
        save_episodes_to_curated_h5(episodes, h5_path)
        return len(episodes)
    # Append new demos cleanly
    with h5py.File(h5_path, "a") as hf:
        grp = hf["data"]
        idx = len(grp.keys())
        for ep in episodes:
            dg = grp.create_group(f"demo_{idx}")
            og = dg.create_group("obs")
            for k, arr in ep["arrays"].items():
                if k.startswith("obs/"):
                    og.create_dataset(k[4:], data=arr, compression="gzip", compression_opts=4)
                else:
                    dg.create_dataset(k, data=arr, compression="gzip", compression_opts=4)
            dg.attrs["scene_name"] = ep.get("scene_name", "")
            dg.attrs["difficulty_axis"] = ep.get("difficulty_axis", "")
            idx += 1
        return idx


def train_act(h5_path: Path, ckpt_path: Path, *, epochs: int, horizon: int = 16, batch_size: int = 256, seed: int = 42) -> float:
    t0 = time.time()
    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts/linux/train-student-policy.py"),
            "--dataset", str(h5_path),
            "--out", str(ckpt_path),
            "--arch", "act",
            "--horizon", str(horizon),
            "--epochs", str(epochs),
            "--batch-size", str(batch_size),
            "--lr", "4e-4",
            "--seed", str(seed),
        ],
        check=True,
    )
    return round(time.time() - t0, 2)


def eval_ckpt_on_suite(
    ckpt_path: Path,
    suite_items: list[dict[str, Any]],
    out_dir: Path,
    *,
    exec_horizon: int = 12,
    max_steps: int = 580,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    per_axis: dict[str, list[int]] = {ax: [] for ax in AXES}
    for idx, item in enumerate(suite_items):
        ej = out_dir / f"eval_{idx:02d}_s{item['seed']}.json"
        subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "scripts/linux/eval-student-policy.py"),
                "--ckpt", str(ckpt_path),
                "--suite", "scene_factory",
                "--v2s-scene", str(item["spec_path"]),
                "--seeds", str(item["seed"]),
                "--max-steps", str(max_steps),
                "--exec-horizon", str(exec_horizon),
                "--img-size", "128",
                "--out", str(ej),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
        )
        r = json.loads(ej.read_text(encoding="utf-8"))["per_seed"][0]
        r["difficulty_axis"] = item["axis"]
        r["spec_path"] = item["spec_path"]
        rows.append(r)
        per_axis.setdefault(item["axis"], []).append(int(r["success"]))
    overall = sum(int(r["success"]) for r in rows) / max(1, len(rows))
    axis_sr = {ax: round(sum(v) / max(1, len(v)), 4) for ax, v in per_axis.items() if v}
    return {
        "n_eval": len(rows),
        "n_success": sum(int(r["success"]) for r in rows),
        "overall_sr": round(overall, 4),
        "per_axis_sr": axis_sr,
        "episodes": rows,
    }


def run_counterfactual_attribution(
    cat: dict,
    ckpt_path: Path,
    failed_items: list[dict[str, Any]],
    cf_dir: Path,
    *,
    max_cases: int = 4,
    exec_horizon: int = 12,
) -> tuple[dict[str, Any], int]:
    """Run REAL same-policy, same-budget physical counterfactual forks on failed validation scenes!"""
    cf_dir.mkdir(parents=True, exist_ok=True)
    interventions = [
        ("remove_clutter", {"remove_clutter": True}),
        ("normalize_height_visual", {"normalize_height_visual": True}),
        ("normalize_physics", {"normalize_physics": True}),
        ("canonical_asset", {"target": "alphabet_soup", "destination": "plate"}),
    ]
    gains: dict[str, list[float]] = {name: [] for name, _ in interventions}
    eval_count = 0
    cases = failed_items[:max_cases]
    for ci, item in enumerate(cases):
        orig_sr = 0.0  # verified failed on exact same checkpoint
        seed = int(item["seed"])
        axis = item["difficulty_axis"]
        for iname, ov in interventions:
            try:
                sc = build_axis_scene_spec(cat, axis, seed, split="val", overrides=ov)
                sp = cf_dir / f"cf_{ci}_{iname}_s{seed}.json"
                sp.write_text(json.dumps(sc, indent=2), encoding="utf-8")
                ej = cf_dir / f"cf_{ci}_{iname}_s{seed}.out.json"
                subprocess.run(
                    [
                        sys.executable,
                        str(REPO_ROOT / "scripts/linux/eval-student-policy.py"),
                        "--ckpt", str(ckpt_path),
                        "--suite", "scene_factory",
                        "--v2s-scene", str(sp),
                        "--seeds", str(seed),
                        "--max-steps", "580",
                        "--exec-horizon", str(exec_horizon),
                        "--img-size", "128",
                        "--out", str(ej),
                    ],
                    check=True,
                    stdout=subprocess.DEVNULL,
                )
                r = json.loads(ej.read_text(encoding="utf-8"))["per_seed"][0]
                eval_count += 1
                gains[iname].append(float(int(r["success"])) - orig_sr)
            except Exception:
                continue
    summary = {k: round(sum(v) / max(1, len(v)), 4) for k, v in gains.items()}
    return {"cases_probed": len(cases), "causal_delta_sr": summary}, eval_count


def query_eua_qwen_curriculum(
    val_res: dict[str, Any],
    cf_res: dict[str, Any],
    round_idx: int,
    vllm_url: str = "http://127.0.0.1:8000/v1/chat/completions",
) -> tuple[dict[str, Any], float]:
    """Ask local Thor Qwen 27B to synthesize causal hypotheses & targeted next-round sampling weights."""
    t0 = time.time()
    prompt = (
        "You are EUA (Environment-Use Agent) designing the next batch of robot manipulation training scenes.\n"
        f"Round {round_idx} student validation per-axis success rates: {json.dumps(val_res['per_axis_sr'])}\n"
        f"Physical counterfactual causal delta_SR (same policy, single-factor intervention): {json.dumps(cf_res['causal_delta_sr'])}\n"
        "Allocate probability weights across the 4 axes: axis_spatial, axis_clutter, axis_height_visual, axis_physics_asset "
        "(must sum to 1.0, each >= 0.05) and choose recovery_prob in [0.0, 0.45].\n"
        "Respond ONLY with valid JSON: "
        '{"hypothesis": "...", "weights": {"axis_spatial": 0.25, "axis_clutter": 0.25, "axis_height_visual": 0.25, "axis_physics_asset": 0.25}, "recovery_prob": 0.2}'
    )
    payload = {
        "model": "Qwen/Qwen3.8-27B-FP8",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.2,
        "max_tokens": 300,
    }
    try:
        req = urllib.request.Request(
            vllm_url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=45) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        txt = data["choices"][0]["message"]["content"]
        s = txt.index("{")
        e = txt.rindex("}") + 1
        parsed = json.loads(txt[s:e])
        w = parsed.get("weights", {})
        clean_w = {ax: max(0.05, float(w.get(ax, 0.25))) for ax in AXES}
        tot = sum(clean_w.values())
        clean_w = {ax: round(v / tot, 4) for ax, v in clean_w.items()}
        rec_p = float(np.clip(float(parsed.get("recovery_prob", 0.2)), 0.0, 0.45))
        return {"hypothesis": str(parsed.get("hypothesis", "")), "weights": clean_w, "recovery_prob": rec_p, "source": "qwen27b"}, round(time.time() - t0, 2)
    except Exception as exc:
        # Honest fallback combining counterfactual delta_sr + failure rate if vLLM unavailable
        fail_w = {ax: (1.0 - float(val_res["per_axis_sr"].get(ax, 0.0))) + 0.10 for ax in AXES}
        cf_map = {
            "axis_clutter": cf_res["causal_delta_sr"].get("remove_clutter", 0.0),
            "axis_height_visual": cf_res["causal_delta_sr"].get("normalize_height_visual", 0.0),
            "axis_physics_asset": cf_res["causal_delta_sr"].get("normalize_physics", 0.0),
            "axis_spatial": cf_res["causal_delta_sr"].get("canonical_asset", 0.0),
        }
        comb = {ax: fail_w[ax] + 0.8 * max(0.0, float(cf_map[ax])) for ax in AXES}
        tot = sum(comb.values())
        clean_w = {ax: round(v / tot, 4) for ax, v in comb.items()}
        return {"hypothesis": f"fallback_counterfactual ({exc})", "weights": clean_w, "recovery_prob": 0.20, "source": "fallback"}, round(time.time() - t0, 2)


def allocate_axis_plan(weights: dict[str, float], n_demos: int) -> list[str]:
    counts = {ax: max(1, int(round(weights[ax] * n_demos))) for ax in AXES}
    diff = n_demos - sum(counts.values())
    top_ax = max(AXES, key=lambda a: weights[a])
    counts[top_ax] = max(1, counts[top_ax] + diff)
    plan = []
    for ax in AXES:
        plan.extend([ax] * counts[ax])
    return plan[:n_demos]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--budget", type=int, default=200, help="Equal demo budget per arm (default 200)")
    ap.add_argument("--rounds", type=int, default=4, help="Curriculum rounds for Arms C & D")
    ap.add_argument("--epochs", type=int, default=80, help="Final student training epochs (identical across all 4 arms)")
    ap.add_argument("--mid-epochs", type=int, default=40, help="Intermediate round training epochs for Arms C & D")
    ap.add_argument("--n-val", type=int, default=16, help="Validation probe scenes (4/axis)")
    ap.add_argument("--n-test", type=int, default=24, help="Strictly held-out OOD test scenes (6/axis)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--arms", default="A,B,C,D", help="Comma-separated arms to run")
    args = ap.parse_args()

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    cat = load_catalog(ASSETS)
    selected_arms = [a.strip().upper() for a in args.arms.split(",") if a.strip()]

    # Build deterministic, strictly disjoint Validation (8001..) and OOD Test (9001..) suites
    val_dir = out / "val_suite"
    test_dir = out / "ood_test_suite"
    val_dir.mkdir(exist_ok=True)
    test_dir.mkdir(exist_ok=True)

    val_items = []
    for i in range(args.n_val):
        ax = AXES[i % len(AXES)]
        seed = 8001 + i
        sp = val_dir / f"val_{i:02d}_{ax}_s{seed}.json"
        if not sp.exists():
            sc = build_axis_scene_spec(cat, ax, seed, split="val")
            sp.write_text(json.dumps(sc, indent=2), encoding="utf-8")
        val_items.append({"axis": ax, "seed": seed, "spec_path": str(sp)})

    test_items = []
    for i in range(args.n_test):
        ax = AXES[i % len(AXES)]
        seed = 9001 + i
        sp = test_dir / f"test_{i:02d}_{ax}_s{seed}.json"
        if not sp.exists():
            sc = build_axis_scene_spec(cat, ax, seed, split="test")
            sp.write_text(json.dumps(sc, indent=2), encoding="utf-8")
        test_items.append({"axis": ax, "seed": seed, "spec_path": str(sp)})

    report_path = out / "benchmark_4arm_report.json"
    report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else {"config": vars(args), "arms": {}}
    report["config"] = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}

    def _save():
        report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    # Arm A: Fixed scene
    if "A" in selected_arms and "A" not in report["arms"]:
        print("\n=== ARM A: FIXED SCENE ===", flush=True)
        adir = out / "arm_A_fixed"
        plan = ["fixed"] * args.budget
        eps, gstats = generate_batch_parallel(cat, plan, seed_start=1000, split="train", recovery_prob=0.0, spec_dir=adir / "specs", workers=args.workers)
        h5 = adir / "train.h5"
        append_or_save_h5(eps, h5)
        ckpt = adir / "act_final.pt"
        train_sec = train_act(h5, ckpt, epochs=args.epochs)
        test_res = eval_ckpt_on_suite(ckpt, test_items, adir / "test_eval")
        report["arms"]["A"] = {
            "name": "Fixed Scene",
            "budget": args.budget,
            "gen_stats": gstats,
            "train_wall_sec": train_sec,
            "counterfactual_evals": 0,
            "eua_llm_calls": 0,
            "eua_wall_sec": 0.0,
            "ood_test": test_res,
        }
        _save()
        print(f"ARM A OOD_SR={test_res['overall_sr']*100:.1f}% per_axis={test_res['per_axis_sr']}", flush=True)

    # Arm B: Random DR
    if "B" in selected_arms and "B" not in report["arms"]:
        print("\n=== ARM B: RANDOM DR ===", flush=True)
        bdir = out / "arm_B_random_dr"
        plan = [AXES[i % len(AXES)] for i in range(args.budget)]
        eps, gstats = generate_batch_parallel(cat, plan, seed_start=2000, split="train", recovery_prob=0.20, spec_dir=bdir / "specs", workers=args.workers)
        h5 = bdir / "train.h5"
        append_or_save_h5(eps, h5)
        ckpt = bdir / "act_final.pt"
        train_sec = train_act(h5, ckpt, epochs=args.epochs)
        test_res = eval_ckpt_on_suite(ckpt, test_items, bdir / "test_eval")
        report["arms"]["B"] = {
            "name": "Random DR",
            "budget": args.budget,
            "gen_stats": gstats,
            "train_wall_sec": train_sec,
            "counterfactual_evals": 0,
            "eua_llm_calls": 0,
            "eua_wall_sec": 0.0,
            "ood_test": test_res,
        }
        _save()
        print(f"ARM B OOD_SR={test_res['overall_sr']*100:.1f}% per_axis={test_res['per_axis_sr']}", flush=True)

    # Shared Round-0 starter specs/episodes for fair C vs D head-to-head
    per_round = args.budget // args.rounds
    rem = args.budget - per_round * args.rounds

    for arm_key in ("C", "D"):
        if arm_key not in selected_arms or arm_key in report["arms"]:
            continue
        is_eua = arm_key == "D"
        print(f"\n=== ARM {arm_key}: {'EUA COUNTERFACTUAL' if is_eua else 'RULE CURRICULUM'} ===", flush=True)
        adir = out / (f"arm_D_eua" if is_eua else "arm_C_rule")
        h5 = adir / "train.h5"
        if h5.exists():
            h5.unlink()
        weights = {ax: 0.25 for ax in AXES}
        rec_p = 0.20
        tot_attempts, tot_accepted, tot_gen_sec, tot_train_sec = 0, 0, 0.0, 0.0
        tot_cf_evals, tot_llm_calls, tot_eua_sec = 0, 0, 0.0
        rounds_log = []
        seed_cursor = 3000 if arm_key == "C" else 5000

        for r in range(args.rounds):
            n_r = per_round + (rem if r == args.rounds - 1 else 0)
            plan = allocate_axis_plan(weights, n_r)
            eps, gstats = generate_batch_parallel(
                cat, plan, seed_start=seed_cursor, split="train", recovery_prob=rec_p, spec_dir=adir / f"r{r}_specs", workers=args.workers
            )
            seed_cursor += max(300, gstats["attempts"] + 20)
            tot_attempts += gstats["attempts"]
            tot_accepted += gstats["accepted"]
            tot_gen_sec += gstats["wall_sec"]
            append_or_save_h5(eps, h5)

            ep_count = args.epochs if r == args.rounds - 1 else args.mid_epochs
            ckpt = adir / (f"act_final.pt" if r == args.rounds - 1 else f"act_r{r}.pt")
            t_sec = train_act(h5, ckpt, epochs=ep_count)
            tot_train_sec += t_sec

            r_entry: dict[str, Any] = {"round": r, "weights_used": weights, "recovery_prob": rec_p, "gen_stats": gstats, "train_sec": t_sec}
            if r < args.rounds - 1:
                val_res = eval_ckpt_on_suite(ckpt, val_items, adir / f"r{r}_val")
                r_entry["val_overall_sr"] = val_res["overall_sr"]
                r_entry["val_per_axis_sr"] = val_res["per_axis_sr"]
                if not is_eua:
                    # Pure deterministic rule-based curriculum from failure stats
                    raw_w = {ax: (1.0 - float(val_res["per_axis_sr"].get(ax, 0.0))) + 0.10 for ax in AXES}
                    tot_w = sum(raw_w.values())
                    weights = {ax: round(v / tot_w, 4) for ax, v in raw_w.items()}
                else:
                    failed = [e for e in val_res["episodes"] if not e["success"]]
                    cf_res, n_cf = run_counterfactual_attribution(cat, ckpt, failed, adir / f"r{r}_cf", max_cases=4)
                    tot_cf_evals += n_cf
                    eua_dec, eua_sec = query_eua_qwen_curriculum(val_res, cf_res, r)
                    tot_llm_calls += 1
                    tot_eua_sec += eua_sec
                    weights = eua_dec["weights"]
                    rec_p = eua_dec["recovery_prob"]
                    r_entry["counterfactual"] = cf_res
                    r_entry["eua_decision"] = eua_dec
            rounds_log.append(r_entry)

        test_res = eval_ckpt_on_suite(adir / "act_final.pt", test_items, adir / "test_eval")
        report["arms"][arm_key] = {
            "name": "EUA Counterfactual" if is_eua else "Rule Curriculum",
            "budget": args.budget,
            "gen_stats": {
                "accepted": tot_accepted,
                "attempts": tot_attempts,
                "pass_rate": round(tot_accepted / max(1, tot_attempts), 4),
                "wall_sec": round(tot_gen_sec, 2),
            },
            "train_wall_sec": round(tot_train_sec, 2),
            "counterfactual_evals": tot_cf_evals,
            "eua_llm_calls": tot_llm_calls,
            "eua_wall_sec": round(tot_eua_sec, 2),
            "rounds": rounds_log,
            "ood_test": test_res,
        }
        _save()
        print(f"ARM {arm_key} OOD_SR={test_res['overall_sr']*100:.1f}% per_axis={test_res['per_axis_sr']}", flush=True)

    # Write clean Markdown summary table
    lines = [
        f"# 4-Arm Equal-Budget EUA Benchmark (Budget = {args.budget} demos/arm)",
        "",
        "| Arm | Strategy | OOD Overall SR | Spatial | Clutter | Height/Visual | Physics/Asset | Teacher Pass | Gen Time | CF Evals | LLM Calls |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for k in ("A", "B", "C", "D"):
        if k not in report["arms"]:
            continue
        a = report["arms"][k]
        ot = a["ood_test"]
        pa = ot["per_axis_sr"]
        gs = a["gen_stats"]
        lines.append(
            f"| **{k}** | {a['name']} | **{ot['overall_sr']*100:.1f}%** ({ot['n_success']}/{ot['n_eval']}) | "
            f"{pa.get('axis_spatial',0)*100:.0f}% | {pa.get('axis_clutter',0)*100:.0f}% | "
            f"{pa.get('axis_height_visual',0)*100:.0f}% | {pa.get('axis_physics_asset',0)*100:.0f}% | "
            f"{gs['pass_rate']*100:.1f}% | {gs['wall_sec']:.0f}s | {a['counterfactual_evals']} | {a['eua_llm_calls']} |"
        )
    (out / "benchmark_4arm_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
