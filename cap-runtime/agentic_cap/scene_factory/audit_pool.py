"""Independent smoke tests for candidate geometry, including negative goals."""
import argparse
import json
from pathlib import Path
import tempfile
import numpy as np

from .pool import DEST, paths, resolve
from .layout_solver import compile_scene
from .pipeline import write
from .physics_gate import inspect_layout
from ..video2sim_env import make_video2sim_adapter


def check(name, dest, root):
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        tmp = Path(tmp)
        spec = tmp/"spec.json"
        write(spec, compile_scene(resolve([name,dest], tmp), DEST[dest], 101, source=name, dest=dest))
        ad = make_video2sim_adapter(spec, camera_height=240, camera_width=320)
        try:
            ad.reset("scene_factory:0",seed=101)
            e = ad._env.env
            if ad.check_success():
                raise ValueError("goal initially true")
            stats = inspect_layout(e)
            sim = e.sim
            t = e._v2s_objects[0]
            point = sim.data.body_xpos[e._v2s_body_ids[dest]].copy()
            point[2] += 0.25
            sim.data.set_joint_qpos(t.joints[0],np.r_[point,[1,0,0,0]])
            sim.forward()
            if ad.check_success():
                raise ValueError("floating false positive")
            return stats
        finally:
            ad.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root",type=Path)
    root = ap.parse_args().root
    with (root/"pool-audit.jsonl").open("x") as stream:
        for name in sorted(paths().keys()-DEST.keys()):
            row = dict(name=name)
            try:
                row["checks"] = check(name,"plate",root)
            except Exception as exc:
                row["error"] = str(exc)[:400]
            print(json.dumps(row),file=stream,flush=True)


if __name__ == "__main__":
    main()
