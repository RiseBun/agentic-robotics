"""Freeze a balanced request matrix before running any simulator episode."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

from .pipeline import OPTIONS, write, propose, validate
from .pool import inventory

MATRIX = [
    ("alphabet_soup","basket"), ("HoneyBottle003","plate"), ("cream_cheese","red_basket"),
    ("akita_black_bowl","plate"), ("butter","wooden_tray"), ("white_porcelain_mug","yellow_plate"),
    ("tomato_sauce","basket"), ("GlassCup006","plate"), ("moka_pot","wooden_tray"),
    ("akita_black_bowl","plate"), ("red_bowl","yellow_plate"), ("chocolate_pudding","red_basket"),
    ("akita_black_bowl","plate"), ("HoneyBottle002","yellow_plate"), ("alphabet_soup","red_basket"),
    ("white_bowl","plate"), ("akita_black_bowl","plate"), ("popcorn","basket"),
    ("akita_black_bowl","plate"), ("alphabet_soup","basket"), ("cream_cheese","red_basket"),
    ("GlassCup007","yellow_plate"), ("HoneyBottle009","plate"), ("yellow_moka_pot","wooden_tray"),
]


def freeze(root):
    root.mkdir(parents=True)
    write(root/"inventory.json", [dict(path=str(p), name=k, role=r) for p,k,r in inventory()])
    requests = []
    for i,(target,dest) in enumerate(MATRIX):
        row = dict(index=i, seed=101+i, split="train" if i < 18 else "test")
        graph = dict(target=target, destination=dest, cup=OPTIONS["cup"][i%2],
                     honey=OPTIONS["honey"][i//2%2], extra=OPTIONS["extra"][i//3%2],
                     table=OPTIONS["table"][i//2%2], wall=OPTIONS["wall"][i%3])
        validate(graph)
        requests.append(dict(row, graph=graph))
    write(root/"plan.json", requests)


def execute(root,row):
    name = f"s{row['index']:02d}"
    out = root/name
    if out.exists():
        return
    graph = root/(name+".json")
    write(graph, row["graph"])
    cmd = [sys.executable, "-u", "-m", "agentic_cap.scene_factory.pipeline",
           "--graph", str(graph), "--seed", str(row["seed"]), "--split", row["split"], "--out", str(out)]
    with (root/(name+".log")).open("w") as log:
        result = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
    print(name, result.returncode, (out/"report.json").read_text()[-260:] if (out/"report.json").exists() else "no report", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    if not args.root.exists():
        freeze(args.root)
    rows = json.loads((args.root/"plan.json").read_text())
    with ThreadPoolExecutor(args.workers) as executor:
        list(executor.map(lambda row: execute(args.root,row), rows))


if __name__ == "__main__":
    main()
