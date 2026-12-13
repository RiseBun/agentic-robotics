"""Assemble only verified direct demonstrations. Retain all outcomes for evaluation."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import h5py
import numpy as np

from .pipeline import write


def read(p):
    return json.loads(p.read_text())


def inspect(root, row):
    scene = root/f"s{row['index']:02d}"
    if not (scene/"report.json").exists():
        raise FileNotFoundError(scene)
    report = read(scene/"report.json")
    result = dict(**row, report=report, folder=str(scene))
    if report.get("error"):
        return dict(result, reason="runtime_error")
    spec = read(scene/"scene_spec.json")
    graph = row["graph"]
    if (read(scene/"graph.json") != graph or row["seed"] != spec["seed"]
            or row["split"] != spec["split"] or graph["target"] != spec["goal"]["target_id"]
            or graph["destination"] != spec["goal"]["destination_id"]):
        raise ValueError(f"{scene} manifest mismatch")
    arm = scene/"pilot/arm_verified_v3"
    ep = read(arm/f"ep_t0_s{row['seed']}.json")
    if ep["episodeId"] != report["episode"] or ep["language"] != spec["task_language"]:
        raise ValueError(f"{scene} episode mismatch")
    rec = arm/"runtime-records"/ep["episodeId"]
    private = [json.loads(line) for line in (rec/"evaluation-private.jsonl").read_text().splitlines()]
    result.update(last=private[-1], actions=[x.get("primitive",x.get("decision")) for x in ep["trace"]])
    if not (report["settled"] and report["preflight"] and report["offline"] and report["public"]
            and ep["finalStatus"] == "completed_verified" and private[-1]["check_success"]
            and not ep["falseCompletion"]):
        return dict(result, reason="verification")
    if row["split"] == "test":
        return dict(result, reason="holdout")
    if not report.get("curated_steps"):
        raise ValueError(f"missing data {scene}")
    with h5py.File(rec/"demo_trajectory.h5") as f:
        actions = f["actions"][:]
        ticks = f["ticks"][:]
        closed = actions[:,7] < 0.5
        flips = int(np.count_nonzero(np.diff(closed)))
        result.update(flips=flips, steps=len(ticks))
        if flips != 2 or closed[0] or closed[-1]:
            return dict(result, reason="gripper_cycle")
        if any(x.get("execution") == "failed" for x in ep["trace"]):
            return dict(result, reason="retry")
        for name in ["agentview_rgb","wrist_rgb"]:
            rgb = f["obs/"+name]
            if len(rgb) != len(ticks) or rgb[0].std() < 1 or np.array_equal(rgb[0],rgb[-1]):
                return dict(result, reason="camera")
    return dict(result, reason="accepted", arm=str(arm))


def assemble(root):
    plan = read(root/"plan.json")
    rows = [inspect(root,r) for r in plan]
    if len({r["seed"] for r in rows}) != len(rows):
        raise ValueError("overlap between scene seeds")
    write(root/"audit.json", rows)
    selected = [r for r in rows if r["reason"] == "accepted"]
    if not selected:
        raise ValueError("no clean demonstrations")
    dest = root/"train.h5"
    if dest.exists():
        raise FileExistsError(dest)
    subprocess.run([sys.executable,"scripts/linux/build-curation-dataset.py","--runs",
                    *[r["arm"] for r in selected],"--max-grip-flips","2","--out",str(dest)],check=True)
    with h5py.File(dest,"r+") as f:
        assert len(f["data"]) == len(selected)
        for demo in f["data"].values():
            r, = [r for r in selected if r["report"]["episode"] == demo.attrs["episode_id"]]
            assert r["split"] == "train" and r["seed"] == demo.attrs["seed"]
            assert len(demo["actions"]) == len(demo["delta_eef_xyz"]) == r["steps"]
            for key in ("target","destination"):
                demo.attrs[key] = r["graph"][key]
            demo.attrs["scene_index"] = r["index"]
            with h5py.File(Path(r["arm"])/"runtime-records"/r["report"]["episode"]/"demo_trajectory.h5") as src:
                for key in ("ticks", "sim_times"):
                    demo.create_dataset(key, data=src[key][:])
    summary = {}
    for split in ("train","test"):
        group = [r for r in rows if r["split"] == split]
        summary[split] = dict(planned=len(group), settled=sum(bool(r["report"].get("settled")) for r in group),
                              offline=sum(bool(r["report"].get("offline")) for r in group),
                              public=sum(bool(r["report"].get("public")) for r in group),
                              both=sum(bool(r["report"].get("public") and r["report"].get("offline")) for r in group),
                              accepted=sum(r["reason"] == "accepted" for r in group))
    write(root/"summary.json",summary)
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    assemble(parser.parse_args().root)
