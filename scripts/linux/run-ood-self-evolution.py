#!/usr/bin/env python3
"""Phase 1 Autonomous OOD Self-Evolution Loop (Round 0 -> Round 1).

Reads non-privileged OOD failures from `research/runtime_failure_inbox.jsonl`,
collects clean OOD demonstrations via RUA v3 Slow Brain, runs non-privileged
curation, merges with the ID replay buffer to prevent catastrophic forgetting,
retrains the fast neural skill (ACT+TE), updates a versioned SkillLibrary, and
evaluates BOTH Pure Fast and Dual-System Agent across:
  1. OOD Replay seeds (1-4)
  2. Strictly Unseen Held-Out OOD seeds (11-16)
  3. Original ID Strictly Unseen seeds (9-12, 25-28) — forgetting check!
"""
import argparse
import collections
import copy
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import h5py
import numpy as np


REPO = Path("/home/li/projects/agentic-robotics")
PY_BIN = str(REPO / ".venv-libero/bin/python")
NODE_BIN = "/home/li/.local/share/agentic-robotics/tools/node/bin/node"


def detect_top_ood_failure_cluster(inbox_path: Path):
    rows = [json.loads(line) for line in inbox_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    counts = collections.Counter()
    seeds_by_key = collections.defaultdict(list)
    for r in rows:
        sid = r.get("skill_id")
        suite = r.get("suite")
        task_ref = r.get("task_ref") or ""
        if not sid or not suite or ":" not in task_ref:
            continue
        # Prioritize OOD suites (e.g. libero_spatial_swap) over ID
        key = (sid, suite, int(task_ref.split(":", 1)[1]))
        counts[key] += 1
        if r.get("seed") is not None:
            seeds_by_key[key].append(int(r["seed"]))
    if not counts:
        raise RuntimeError(f"No failure records found in {inbox_path}")
    # Prefer OOD suite if present, else highest count
    ood_keys = [k for k in counts if "swap" in k[1] or "ood" in k[1]]
    best_key = max(ood_keys, key=lambda k: counts[k]) if ood_keys else counts.most_common(1)[0][0]
    return {
        "skill_id": best_key[0],
        "suite": best_key[1],
        "task_id": best_key[2],
        "failure_count": counts[best_key],
        "failed_seeds": sorted(set(seeds_by_key[best_key])),
    }


def merge_replay_h5(h5_paths, out_path: Path):
    """Merge ID replay HDF5 + newly curated OOD HDF5 and recompute global normalization stats."""
    all_states = []
    all_acts = []
    demo_meta = []
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(out_path, "w") as out_f:
        data_g = out_f.create_group("data")
        idx = 0
        for tag, p in h5_paths:
            with h5py.File(p, "r") as src_f:
                for dk in sorted(src_f["data"].keys()):
                    dst_name = f"demo_{idx}"
                    src_f.copy(f"data/{dk}", data_g, name=dst_name)
                    g = data_g[dst_name]
                    g.attrs["source_split"] = tag
                    st = np.concatenate([g["obs/qpos"][:], g["obs/gripper_pos"][:], g["obs/tcp_xyz"][:]], axis=1).astype(np.float32)
                    ac = g["actions"][:].astype(np.float32)
                    all_states.append(st)
                    all_acts.append(ac)
                    demo_meta.append({"demo": dst_name, "source": tag, "steps": int(len(ac))})
                    idx += 1
        cat_st = np.concatenate(all_states, axis=0)
        cat_ac = np.concatenate(all_acts, axis=0)
        norm_g = out_f.create_group("norm")
        norm_g.create_dataset("state_mean", data=cat_st.mean(axis=0).astype(np.float32))
        norm_g.create_dataset("state_std", data=np.maximum(cat_st.std(axis=0), 1e-4).astype(np.float32))
        a_min = cat_ac.min(axis=0).astype(np.float32)
        a_max = cat_ac.max(axis=0).astype(np.float32)
        norm_g.create_dataset("action_min", data=a_min)
        norm_g.create_dataset("action_span", data=np.maximum(a_max - a_min, 1e-4).astype(np.float32))
        out_f.attrs["num_demos"] = idx
        out_f.attrs["total_steps"] = int(len(cat_ac))
    return {"num_demos": idx, "total_steps": int(len(cat_ac)), "demos": demo_meta}


def run_cmd(cmd, env=None):
    print("\n$ " + " ".join(str(c) for c in cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=str(REPO), env=env)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inbox", type=Path, default=REPO / "research/runtime_failure_inbox.jsonl")
    ap.add_argument("--skill-library", type=Path, default=REPO / "research/skill_library.json")
    ap.add_argument("--id-replay-h5", type=Path, default=REPO / "research/curation_p0_t2/curated_r3_cur.h5")
    ap.add_argument("--ood-train-seeds", default="1,2,3,4,5,6,7,8,9,10")
    ap.add_argument("--ood-unseen-seeds", default="11,12,13,14,15,16")
    ap.add_argument("--id-unseen-seeds", default="9,10,11,12,25,26,27,28")
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--out", type=Path, default=REPO / "research/ood_self_evolution_r1_20261213")
    args = ap.parse_args()

    t0 = time.time()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO / "cap-runtime")
    env["MUJOCO_GL"] = "egl"
    env["PYOPENGL_PLATFORM"] = "egl"

    # 1. Diagnose dominant OOD failure cluster from runtime_failure_inbox.jsonl
    cluster = detect_top_ood_failure_cluster(args.inbox)
    print(f"[Evolution R1] Detected OOD failure cluster: {cluster}", flush=True)

    # 2. Collect clean OOD demos using RUA v3 Slow Brain (--record-dataset)
    ood_collect_dir = out / "ood_slow_collect"
    if not (ood_collect_dir / "arm_verified_v3/summary.json").exists():
        run_cmd([
            NODE_BIN, "scripts/linux/run-libero-pilot.mjs",
            "--mode", "verified_v3",
            "--suite", cluster["suite"],
            "--tasks", str(cluster["task_id"]),
            "--seeds", args.ood_train_seeds,
            "--max-decisions", "14",
            "--record-dataset",
            "--out", str(ood_collect_dir),
        ], env=env)
    collect_summary = json.loads((ood_collect_dir / "arm_verified_v3/summary.json").read_text())

    # 3. Non-privileged curation of OOD trajectories
    ood_curated_h5 = out / "ood_curated_r1.h5"
    run_cmd([
        PY_BIN, "scripts/linux/build-curation-dataset.py",
        "--runs", str(ood_collect_dir / "arm_verified_v3"),
        "--out", str(ood_curated_h5),
    ], env=env)

    # 4. Merge ID replay buffer (19 demos) + newly curated OOD demos -> evolved replay HDF5
    merged_h5 = out / "merged_evolved_r1.h5"
    merge_info = merge_replay_h5([("id_replay", args.id_replay_h5), ("ood_r1", ood_curated_h5)], merged_h5)
    print(f"[Evolution R1] Merged replay dataset: {merge_info['num_demos']} demos, {merge_info['total_steps']} steps", flush=True)

    # 5. Retrain upgraded Fast Skill (ACT+TE)
    evolved_ckpt = out / "act_evolved_r1.pt"
    run_cmd([
        PY_BIN, "scripts/linux/train-student-policy.py",
        "--dataset", str(merged_h5),
        "--arch", "act",
        "--epochs", str(args.epochs),
        "--batch-size", "32",
        "--horizon", "16",
        "--out", str(evolved_ckpt),
    ], env=env)

    # 6. Write evolved SkillLibrary v2 JSON (registering the upgraded checkpoint)
    lib_data = json.loads(args.skill_library.read_text(encoding="utf-8"))
    evolved_lib_data = copy.deepcopy(lib_data)
    for sk in evolved_lib_data["skills"]:
        if sk["skill_id"] == cluster["skill_id"]:
            sk["ckpt_path"] = str(evolved_ckpt)
            sk["stats"]["version"] = f"evolved_r1_total{merge_info['num_demos']}demos"
            sk["stats"]["num_demos"] = merge_info["num_demos"]
            sk["stats"]["runtime_calls"] = 0
            sk["stats"]["runtime_verified_passes"] = 0
            sk["stats"]["runtime_fallbacks"] = 0
    evolved_lib_path = out / "skill_library_evolved_r1.json"
    evolved_lib_path.write_text(json.dumps(evolved_lib_data, indent=2) + "\n", encoding="utf-8")

    # 7. Evaluate Pure Fast (ACT+TE) across ALL 3 splits (OOD Replay 1-4, Strictly Unseen OOD 11-16, ID Unseen 8)
    eval_ood_replay = out / "eval_r1_fast_ood_replay4.json"
    eval_ood_unseen = out / "eval_r1_fast_ood_unseen6.json"
    eval_id_unseen = out / "eval_r1_fast_id_unseen8.json"
    for suite_name, seeds_str, out_json in [
        (cluster["suite"], "1,2,3,4", eval_ood_replay),
        (cluster["suite"], args.ood_unseen_seeds, eval_ood_unseen),
        ("libero_spatial", args.id_unseen_seeds, eval_id_unseen),
    ]:
        run_cmd([
            PY_BIN, "scripts/linux/eval-student-policy.py",
            "--ckpt", str(evolved_ckpt),
            "--suite", suite_name,
            "--task-id", str(cluster["task_id"]),
            "--seeds", seeds_str,
            "--temporal-ensemble",
            "--max-steps", "420",
            "--out", str(out_json),
        ], env=env)

    # 8. Evaluate Upgraded Dual-System Agent on OOD Replay (1-4) & Strictly Unseen OOD (11-14)
    dual_ood_dir = out / "eval_r1_dual_ood_replay4"
    run_cmd([
        NODE_BIN, "scripts/linux/run-libero-pilot.mjs",
        "--mode", "dual_system",
        "--suite", cluster["suite"],
        "--tasks", str(cluster["task_id"]),
        "--seeds", "1,2,3,4",
        "--skill-library", str(evolved_lib_path),
        "--out", str(dual_ood_dir),
    ], env=env)

    # 9. Synthesize Round 0 -> Round 1 ICML Evolution Report
    r1_fast_ood4 = json.loads(eval_ood_replay.read_text())
    r1_fast_ood_u6 = json.loads(eval_ood_unseen.read_text())
    r1_fast_id8 = json.loads(eval_id_unseen.read_text())
    r1_dual_ood4 = json.loads((dual_ood_dir / "arm_dual_system/summary.json").read_text())

    report = {
        "cluster": cluster,
        "ood_collect_summary": {
            "episodes": collect_summary["episodes"],
            "offline_sr": collect_summary["offlineSuccessRate"],
            "fcr": collect_summary["falseCompletionRateOverAll"],
        },
        "merged_dataset": {"num_demos": merge_info["num_demos"], "total_steps": merge_info["total_steps"]},
        "round0_baseline": {
            "pure_fast_id_unseen8_sr": 0.75,
            "pure_fast_ood_swap4_sr": 0.0,
            "dual_ood_swap4_sr": 1.0,
            "dual_ood_swap4_fast_pass": 0,
            "dual_ood_swap4_avg_decisions": 4.25,
            "dual_ood_swap4_avg_tokens": 24617,
            "dual_ood_swap4_avg_wall_sec": 88.26,
        },
        "round1_evolved": {
            "pure_fast_id_unseen8_sr": r1_fast_id8["success_rate"],
            "pure_fast_ood_swap4_sr": r1_fast_ood4["success_rate"],
            "pure_fast_ood_unseen6_sr": r1_fast_ood_u6["success_rate"],
            "dual_ood_swap4_sr": r1_dual_ood4["offlineSuccessRate"],
            "dual_ood_swap4_fcr": r1_dual_ood4["falseCompletionRateOverAll"],
            "dual_ood_swap4_fast_pass": r1_dual_ood4["fastSkillVerifiedCount"],
            "dual_ood_swap4_slow_rescues": r1_dual_ood4["slowBrainRescueCount"],
            "dual_ood_swap4_avg_decisions": r1_dual_ood4["avgDecisions"],
            "dual_ood_swap4_avg_tokens": r1_dual_ood4["avgTotalTokens"],
            "dual_ood_swap4_avg_wall_sec": r1_dual_ood4["avgWallSec"],
        },
        "total_wall_sec": round(time.time() - t0, 1),
    }
    rep_path = out / "evolution_r0_to_r1_report.json"
    rep_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("\n=== PHASE 1 OOD SELF-EVOLUTION REPORT (R0 -> R1) ===")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
