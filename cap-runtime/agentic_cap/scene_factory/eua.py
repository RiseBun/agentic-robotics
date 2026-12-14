"""One offline Environment-Use Agent round on a fresh training scene."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys

import h5py
import requests

from .env_agent import (DEFAULT_MODEL, DEFAULT_VLLM_URL, build_and_validate_hybrid_scene,
                        propose_hybrid_scene, validate_scene_spec)
from .pipeline import ASSETS
from .recording import quality_issue, validate_raw

AXES = {
    "target_x": ("target_id", 0, -0.09, 0.09),
    "target_y": ("target_id", 1, -0.19, -0.08),
    "destination_x": ("destination_id", 0, -0.09, 0.09),
    "destination_y": ("destination_id", 1, 0.09, 0.20),
}
STEP_MM = 20


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check_scene(scene):
    if scene["schema"] != "scene_factory.v1" or scene.get("split") != "train":
        raise ValueError("EUA accepts training scenes only")
    if scene.get("physics_dr", {}).get("action_delay_ticks", 0):
        raise ValueError("paired runners do not support action delay")


def edit(scene, axis, mm):
    """One DOF only. Never resample the layout or physical parameters."""
    check_scene(scene)
    if axis not in AXES or mm not in (-STEP_MM, STEP_MM):
        raise ValueError("unsupported intervention")
    result = copy.deepcopy(scene)
    role, idx, lo, hi = AXES[axis]
    obj = next(o for o in result["objects"] if o["id"] == result["goal"][role])
    xy = obj["world_xy"]
    xy[idx] += mm / 1000
    if not lo <= xy[idx] <= hi:
        raise ValueError("outside layout solver bounds")
    for other in result["objects"]:
        if other is not obj and math.dist(xy, other["world_xy"]) < obj["radius"] + other["radius"] + 0.035:
            raise ValueError("insufficient clearance")
    return result


def feasible_axes(scene):
    check_scene(scene)
    choices = []
    for axis in AXES:
        try:
            for mm in (-STEP_MM, STEP_MM):
                edit(scene, axis, mm)
        except ValueError:
            continue
        choices.append(axis)
    return choices


def choose_axis(feedback, choices, seed, planner):
    if not choices:
        raise ValueError("no feasible paired edit")
    if planner == "qwen":
        schema = {"type": "object", "additionalProperties": False,
                  "properties": {"axis": {"type": "string", "enum": choices},
                                 "hypothesis": {"type": "string"}},
                  "required": ["axis", "hypothesis"]}
        response = requests.post(DEFAULT_VLLM_URL, timeout=75, json={
            "model": DEFAULT_MODEL, "seed": seed, "temperature": 0.0, "max_tokens": 256,
            "chat_template_kwargs": {"enable_thinking": False},
            "response_format": {"type": "json_schema", "json_schema": {"name": "edit", "schema": schema}},
            "messages": [
                {"role": "system", "content": (
                    "Select one feasible tabletop position axis for a paired +/-20 mm experiment. "
                    "Probe where the teacher can solve and the student struggles. A phase label is only "
                    "a heuristic. Predict only observable changes in success or phase, without inventing causes. "
                    "The offset changes initial position, never success tolerance. Return JSON only.")},
                {"role": "user", "content": json.dumps({"choices": choices, "feedback": feedback})},
            ],
        })
        response.raise_for_status()
        proposal = json.loads(response.json()["choices"][0]["message"]["content"])
        if (set(proposal) != {"axis", "hypothesis"} or proposal["axis"] not in choices
                or not isinstance(proposal["hypothesis"], str)):
            raise ValueError("invalid Qwen proposal")
        return dict(proposal, planner=planner, model=DEFAULT_MODEL)
    if planner != "rule":
        raise ValueError("unsupported planner")
    prefix = "destination" if feedback["phase"].startswith("released") else "target"
    axis = next((a for a in choices if a.startswith(prefix)), choices[0])
    return dict(axis=axis, planner=planner, hypothesis="Probe the phase-associated position.")


def classify(ep, last, student):
    public, offline, physics = ep["publicClaimedSuccess"], ep["offlineSuccess"], last["check_success"]
    if any(type(x) is not bool for x in (public, offline, physics, student["success"])):
        raise ValueError("missing binary outcome")
    if ep["finalStatus"] == "llm_error":
        raise ValueError("teacher LLM unavailable")
    if ep.get("falseCompletion") or len({public, offline, physics, ep["finalStatus"] == "completed_verified"}) != 1:
        return "disagreement"
    if public:
        placement = last["placement"]
        if placement["destination_only"] is not True or not 0.90 <= placement["upright"] <= 1.000001:
            return "disagreement"
        return "both_solved" if student["success"] else "teacher_only"
    return "student_only" if student["success"] else "both_failed"


def score(folder, scene, ckpt):
    check_scene(scene)
    arm = folder / "teacher/arm_verified_v3"
    seed = scene["seed"]
    ep = read(arm / f"ep_t0_s{seed}.json")
    records = arm / "runtime-records" / ep["episodeId"]
    last = json.loads((records / "evaluation-private.jsonl").read_text().splitlines()[-1])
    student_eval = read(folder / "student.json")
    student, = student_eval["per_seed"]
    if (scene != read(folder / "scene_spec.json")
            or any(x["seed"] != seed for x in (ep, last, student))
            or any(x["suite"] != "scene_factory" for x in (ep, last, student_eval))
            or any(x["language"] != scene["task_language"] for x in (ep, student_eval))
            or ep.get("fastSkillAttempted") or student_eval["max_steps"] != 560
            or ep["mode"] != "verified_v3" or ep["trial"] != "r3"
            or last["task_ref"] != "scene_factory:" + scene["scene_name"]
            or Path(student_eval["ckpt"]).resolve() != ckpt.resolve()
            or student_eval["arch"] != "act" or student_eval["temporal_ensemble"] is not True):
        raise ValueError("mismatched evaluation records")
    label = classify(ep, last, student)
    row = dict(label=label, episode_id=ep["episodeId"], teacher_status=ep["finalStatus"], public=ep["publicClaimedSuccess"],
               physical=last["check_success"], offline=ep["offlineSuccess"], teacher_sec=ep["wallSec"], student=student["success"],
               student_sec=student["wall_sec"], phase=student["diagnosis_phase"],
               steps=student["steps"], stalled_steps=student["stalled_steps"])
    if label == "teacher_only":
        raw = records / "demo_trajectory.h5"
        with h5py.File(raw, "r") as f:
            if f.attrs["seed"] != seed or f.attrs["scene_name"] != scene["scene_name"]:
                raise ValueError("wrong demonstration")
            row.update(raw_steps=validate_raw(f), trajectory=str(raw.resolve()), raw_sha256=digest(raw),
                       quality_issue=quality_issue(f, ep["trace"], f["actions"][:, 7] < 0.5))
    return row


def run_logged(cmd, path, timeout):
    with path.open("w") as log:
        with subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                              env=dict(os.environ, RUA_TRIAL="r3")) as proc:
            try:
                code = proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                raise
            if code:
                raise RuntimeError(f"exit {code}, see {path}")


def evaluate(folder, ckpt, ckpt_hash):
    spec = folder / "scene_spec.json"
    scene = read(spec)
    check_scene(scene)
    seed = str(scene["seed"])
    sha = digest(spec)
    if (folder / "teacher").exists() or (folder / "student.json").exists():
        raise FileExistsError("refusing to overwrite prior evaluation")
    if digest(ckpt) != ckpt_hash:
        raise ValueError("checkpoint changed")
    run_logged(["node", "scripts/linux/run-libero-pilot.mjs", "--mode", "verified_v3",
                "--factory-scene", spec, "--seeds", seed, "--max-decisions", "9",
                "--record-dataset", "--out", folder / "teacher"], folder / "teacher.log", 600)
    if digest(spec) != sha:
        raise ValueError("scene changed after RUA")
    run_logged([sys.executable, "scripts/linux/eval-student-policy.py", "--ckpt", ckpt,
                "--suite", "scene_factory", "--v2s-scene", spec, "--seeds", seed, "--max-steps",
                "560", "--temporal-ensemble", "--out", folder / "student.json"], folder / "student.log", 180)
    if digest(spec) != sha or digest(ckpt) != ckpt_hash:
        raise ValueError("inputs changed during paired evaluation")
    return score(folder, scene, ckpt)


def feedback_for(row):
    # Keep private pose, reward, files and execution traces out of the planner prompt.
    return {k: row[k] for k in ("label", "teacher_status", "student", "steps", "phase", "stalled_steps")}


def write_report(root, report):
    save(root / "report.json", report)
    queue = [r for r in report["results"] if r["label"] == "teacher_only"
             and "quality_issue" in r and r["quality_issue"] is None]
    save(root / "curriculum.json", {"seed": report["seed"], "ckpt_sha256": report["ckpt_sha256"],
                                    "review_candidates": queue})


def run_pair(root, ckpt, report, planner):
    control = report["results"][0]
    if control["label"] in {"disagreement", "error"}:
        raise ValueError("unreliable control")
    path = root / "control/scene_spec.json"
    if digest(path) != control["scene_sha256"]:
        raise ValueError("control changed before proposal")
    scene = read(path)
    choices = feasible_axes(scene)
    feedback = feedback_for(control)
    plan = choose_axis(feedback, choices, scene["seed"], planner)
    report.update(choices=choices, feedback=feedback, plan=plan)
    write_report(root, report)
    print(plan, flush=True)
    for mm in (-STEP_MM, STEP_MM):
        folder = root / f"edit_{mm:+d}mm"
        folder.mkdir()
        row = dict(name=folder.name, offset_mm=mm)
        try:
            spec = folder / "scene_spec.json"
            save(spec, edit(scene, plan["axis"], mm))
            row.update(scene_sha256=digest(spec), scene=str(spec.resolve()))
            save(folder / "preflight.json", validate_scene_spec(spec))
            row.update(evaluate(folder, ckpt, report["ckpt_sha256"]))
        except Exception as exc:
            row.update(label="error", error=f"{type(exc).__name__}: {exc}")
        print(row, flush=True)
        report["results"].append(row)
        write_report(root, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--prompt")
    inputs.add_argument("--design", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--dr-level", type=int, choices=(0, 1, 2), default=0,
                        help="Default keeps only the requested assets. Level 1 adds a red ramekin.")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--ckpt", type=Path, help="Local trusted ACT checkpoint. Omit for scene preflight only.")
    parser.add_argument("--planner", choices=["qwen", "rule"], default="qwen")
    args = parser.parse_args()
    root = args.out.resolve()
    root.mkdir(parents=True, exist_ok=False)
    if args.prompt:
        save(root / "request.json", dict(prompt=args.prompt, seed=args.seed, model=DEFAULT_MODEL))
        design = propose_hybrid_scene(args.prompt, seed=args.seed)
    else:
        design = read(args.design)
    save(root / "proposal.json", design)
    folder = root / "control"
    preflight = build_and_validate_hybrid_scene(design, libero_assets_root=ASSETS, out_dir=folder,
                                                seed=args.seed, dr_level=args.dr_level, split="train")
    save(folder / "preflight.json", preflight)
    print(preflight, flush=True)
    if not args.ckpt:
        return
    spec = folder / "scene_spec.json"
    ckpt_hash = digest(args.ckpt)
    report = dict(seed=args.seed, ckpt_sha256=ckpt_hash, results=[])
    row = dict(name="control", offset_mm=0, scene_sha256=digest(spec), scene=str(spec))
    try:
        row.update(evaluate(folder, args.ckpt, ckpt_hash))
    except Exception as exc:
        row.update(label="error", error=f"{type(exc).__name__}: {exc}")
    report["results"].append(row)
    write_report(root, report)
    print(row, flush=True)
    try:
        run_pair(root, args.ckpt, report, args.planner)
    except Exception as exc:
        report["pair_error"] = f"{type(exc).__name__}: {exc}"
        write_report(root, report)
        raise
    if any(r["label"] == "error" for r in report["results"]):
        raise SystemExit("incomplete pair, see report.json")


if __name__ == "__main__":
    main()
