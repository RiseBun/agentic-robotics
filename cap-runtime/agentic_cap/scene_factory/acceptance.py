"""Train a visual ACT baseline on the frozen training split. Evaluate without RUA."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

from .dataset import read
from .pipeline import write


def main(root):
    rows = read(root/"audit.json")
    accepted = [r for r in rows if r["reason"] == "accepted"]
    holdout = [r for r in rows if r["split"] == "test"]
    seeds = {r["seed"] for r in accepted}
    if not seeds or seeds.intersection(r["seed"] for r in holdout):
        raise ValueError("missing training data or seed overlap")
    ckpt = root/"act.pt"
    if not ckpt.exists():
        subprocess.run([sys.executable, "-u", "scripts/linux/train-student-policy.py",
                        "--dataset",str(root/"train.h5"),"--out",str(ckpt),
                        "--epochs","40","--seed","42"],check=True)
    observations = []
    for r in accepted[:2]+holdout:
        spec = Path(r["folder"])/"scene_spec.json"
        if not r["report"].get("preflight"):
            observations.append(dict(index=r["index"],split=r["split"],error="preflight"))
            continue
        dest = root/f"act-{r['index']:02d}.json"
        if not dest.exists():
            subprocess.run([sys.executable, "scripts/linux/eval-student-policy.py",
                            "--ckpt",str(ckpt),"--suite","scene_factory","--v2s-scene",str(spec),
                            "--seeds",str(r["seed"]),"--train-seeds",",".join(map(str,sorted(seeds))),
                            "--max-steps","600","--temporal-ensemble","--out",str(dest)],check=True)
        result, = read(dest)["per_seed"]
        if result["seed"] != r["seed"] or result["seen_in_train"] != (r["split"] == "train"):
            raise ValueError("evaluation provenance mismatch")
        observations.append(dict(index=r["index"], split=r["split"], target=r["graph"]["target"],
                                 target_seen=any(x["graph"]["target"] == r["graph"]["target"] for x in accepted),
                                 **result))
        write(root/"student.json",observations)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    main(parser.parse_args().root)
