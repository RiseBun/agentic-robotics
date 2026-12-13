"""Offline, episode-weighted RUA diagnostics. Never imported by the control loop."""
from collections import Counter, defaultdict, deque
import hashlib
import math
from pathlib import Path
import json
import argparse
import statistics

SUITES = ["libero_spatial_pilot_v3*20261211","libero_pro_swap_v3*","libero_object_v4*",
          "battle2_long_horizon_v2*/libero10*","battle2_long_horizon_v2*/goal*",
          "video2sim_desk_demo/triposr_rua_v2","rua24_dec13/final/s??/pilot"]
STAGES = dict(localize_3d="locate",execute_grasp_transaction="grasp",
              execute_place_transaction="place",verify_state="verify")


def read(p):
    return json.loads(p.read_text())


def episode(p):
    ep = read(p)
    if ep["mode"] != "verified_v3" or ep.get("fastSkillAttempted"):
        raise ValueError(f"Expected pure verified_v3: {p}")
    trace = ep["trace"]
    timers = defaultdict(float)
    events = p.parent/"runtime-records"/ep["episodeId"]/"events.jsonl"
    starts = {}
    plans = 0
    for event in map(json.loads,events.read_text().splitlines()):
        sid = event.get("segment_id") or (event.get("segment") or {}).get("id")
        if event["kind"] == "segment_started":
            starts[sid] = event["time"]
        elif event["kind"] == "segment_finished" and sid in starts:
            stage = STAGES.get(event["segment"]["subgoal"],"other")
            timers[stage] += event["time"] - starts.pop(sid)
        elif event["kind"] == "motion_plan_requested":
            plans += 1
    first = {}
    errors = []
    seen = set()
    repeated = 0
    near_closed = 0
    for row in trace:
        skill = row.get("primitive")
        stage = STAGES.get(skill, "other")
        res = row.get("result") or {}
        ok = row.get("execution") == "completed" and res.get("status") == "verified"
        if skill in STAGES:
            first.setdefault(stage,ok)
        if row.get("error"):
            errors.append(stage)
        if stage == "grasp":
            for a in res.get("attempts", []):
                key = (a.get("candidate_key"),tuple(a.get("contact_xyz",[])))
                if key[0] and key in seen:
                    repeated += 1
                seen.add(key)
            if ok and res.get("gripper_normalized") is not None and res["gripper_normalized"] < .03:
                near_closed += 1
    return dict(file=str(p), suite=ep["suite"], id=ep["episodeId"],seed=ep["seed"],
                wall=ep["wallSec"], public=ep["publicClaimedSuccess"], physical=ep["offlineSuccess"],
                llm=sum((a.get("elapsedMs") or 0) for a in trace)/1000,
                tokens=ep["totalPromptTokens"]+ep["totalCompletionTokens"],
                decisions=ep["decisions"], model_calls=ep.get("modelCalls", ep["decisions"]),
                times=dict(timers), plans=plans,first=first,
                first_error=errors[0] if errors else "none", repeated=repeated,
                near_closed=near_closed, unfinished=len(starts))


def summary(rows):
    n = len(rows)
    wall = sum(x["wall"] for x in rows)
    both = sum(x["physical"] and x["public"] for x in rows)
    return dict(n=n, median_wall=round(statistics.median(x["wall"] for x in rows), 2),
                total_wall_per_verified=round(wall/both, 2) if both else None,
                unfinished_segments=sum(x["unfinished"] for x in rows),
                physical=sum(x["physical"] for x in rows),public=sum(x["public"] for x in rows),
                both=both,
                false_claim=sum(x["public"] and not x["physical"] for x in rows),
                first_stage={k:[sum(bool(x["first"].get(k)) for x in rows),sum(k in x["first"] for x in rows)] for k in ["locate","grasp","place"]},
                first_error_on_fail=Counter(x["first_error"] for x in rows if not x["physical"]),
                repeated=sum(x["repeated"] for x in rows),near_closed_episodes=sum(x["near_closed"]>0 for x in rows),
                mean={k:round(statistics.mean(x[k] for x in rows),2) for k in ["wall","decisions","model_calls","tokens","llm","plans"]},
                time_pct={k:round(100*sum(x["llm"] if k=="llm" else x["times"].get(k,0) for x in rows)/wall,1)
                          for k in ["locate","grasp","place","verify","other","llm"]})


def inspect_scene(folder, spec, digest, archived=False):
    paths = list(folder.glob("arm_verified_v3/ep_t*.json"))
    if len(paths) != 1:
        raise ValueError(f"Expected exactly one episode at {folder}, found {len(paths)}")
    ep = read(paths[0])
    row = episode(paths[0])
    if not archived:
        src = read(folder / "source.json")
        if (src["sha256"], src["seed"], src["trial"]) != (digest, spec["seed"], ep["trial"]):
            raise ValueError(f"Unexpected manifest or trial: {folder}")
        if folder.parent.name != ep["trial"]:
            raise ValueError(f"Trial mismatch: {folder}")
    if row["suite"] != "scene_factory" or row["seed"] != spec["seed"]:
        raise ValueError(f"Unexpected episode: {folder}")
    records = paths[0].parent / "runtime-records" / ep["episodeId"]
    private = records / "evaluation-private.jsonl"
    with private.open() as stream:
        last = json.loads(deque(stream, maxlen=1)[0])
    if (last["seed"], last["check_success"], last["task_ref"]) != (
            spec["seed"], row["physical"], "scene_factory:" + spec["scene_name"]):
        raise ValueError(f"Final score mismatch: {folder}")
    row.update(trial=ep.get("trial", "base"), task=ep["language"],
               last_placement=last.get("placement"), split=spec["split"],
               both=row["physical"] and row["public"], status=ep["finalStatus"])
    if row["both"]:
        if row["status"] != "completed_verified":
            raise ValueError(f"Unexpected completion state: {folder}")
        row["recorded_ticks"] = check_trajectory(records / "demo_trajectory.h5")
    return row


def check_trajectory(path):
    import h5py
    import numpy as np
    with h5py.File(path) as f:
        ticks = f["ticks"][:]
        n = len(ticks)
        if n < 30 or np.any(np.diff(ticks) <= 0):
            raise ValueError(f"Invalid ticks: {path}")
        for name, dim in [("actions", 8), ("obs/tcp_xyz", 3), ("delta_eef_xyz", 3)]:
            if f[name].shape != (n, dim) or not np.isfinite(f[name][:]).all():
                raise ValueError(f"Invalid {name}: {path}")
        valid = np.diff(ticks) == 1
        if not valid.any():
            raise ValueError(f"No contiguous ticks: {path}")
        np.testing.assert_allclose(f["delta_eef_xyz"][:-1][valid],
                                   np.diff(f["obs/tcp_xyz"][:], axis=0)[valid], atol=1e-7)
    return n


def compare(args):
    plan = read(args.source / "plan.json")
    names = [f"s{i:02d}" for i in (args.indices or [x["index"] for x in plan])]
    if len(set(names)) != len(names):
        raise ValueError("Duplicate scene")
    manifest = args.source / "manifest.json"
    expected = read(manifest) if manifest.exists() else {}
    pairs = []
    for name in names:
        src = args.source / name
        path = src / "scene_spec.json"
        spec = read(path)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if manifest.exists() and expected[name] != digest:
            raise ValueError(f"Modified scene: {name}")
        old = inspect_scene(args.reference / name if args.reference else src / "pilot",
                            spec, digest, archived=args.reference is None)
        new = inspect_scene(args.batch / name, spec, digest)
        if old["task"] != new["task"] or old["id"] == new["id"]:
            raise ValueError(f"Invalid comparison: {name}")
        pairs.append(dict(scene=name, sha256=digest, reference=old, candidate=new))
    stats = {arm: summary([p[arm] for p in pairs]) for arm in ["reference", "candidate"]}
    for key in ["physical", "both"]:
        wins = [p["scene"] for p in pairs if p["candidate"][key] and not p["reference"][key]]
        losses = [p["scene"] for p in pairs if p["reference"][key] and not p["candidate"][key]]
        n = len(wins) + len(losses)
        prob = min(1., 2 * sum(math.comb(n, i) for i in range(min(len(wins), len(losses))+1)) / 2**n)
        stats[key + "_change"] = dict(wins=wins, losses=losses, exact_mcnemar_p=prob)
    return dict(metrics=stats, pairs=pairs)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--batch", type=Path)
    parser.add_argument("--source", type=Path, help="Frozen scene root for paired comparison")
    parser.add_argument("--reference", type=Path, help="Use fresh reference instead of archived pilots")
    parser.add_argument("--indices", type=int, nargs="+")
    args = parser.parse_args()
    if args.source and args.batch:
        result = compare(args)
    else:
        if args.source or args.reference or args.indices:
            parser.error("Comparison requires --source and --batch")
        files = sorted(args.batch.glob("*/arm_verified_v3/ep_t*.json")) if args.batch else [
            p for pattern in SUITES for p in sorted(Path("research").glob(pattern+"/arm_verified_v3/ep_t*.json"))]
        rows = [episode(p) for p in files]
        if not rows or len(set(x["id"] for x in rows)) != len(rows):
            raise ValueError("No episodes or duplicate episode ids")
        if not args.batch and len(rows) != 73:
            raise ValueError("Historical reference set changed. Specify a batch.")
        metrics = dict(all=summary(rows))
        factory = [x for x in rows if x["suite"]=="scene_factory"]
        if factory:
            metrics["factory"] = summary(factory)
        result = dict(metrics=metrics, rows=rows)
    print(json.dumps(result["metrics"]))
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
