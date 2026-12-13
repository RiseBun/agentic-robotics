"""Freeze a separate set of novel layouts without looking at any trial results."""
import json
import hashlib
from pathlib import Path
import subprocess
import sys

root = Path("research/rua_r0_r3/holdout")
items = [
    ("alphabet_soup", "red_basket"),
    ("cream_cheese", "basket"),
    ("akita_black_bowl", "yellow_plate"),
    ("GlassCup006", "yellow_plate"),
    ("HoneyBottle003", "wooden_tray"),
    ("white_porcelain_mug", "plate"),
]
root.mkdir(exist_ok=False, parents=True)
plan = []
for i, (target, dest) in enumerate(items):
    graph = dict(target=target, destination=dest, cup=["GlassCup008", "GlassCup006"][i%2],
                 honey=["HoneyBottle007", "HoneyBottle003"][i%2],
                 extra=["second_cup", "red_ramekin"][i%2],
                 table=["table_light_wood", "martin_novak_wood_table"][i%2],
                 wall=["stucco_wall", "dark_blue_wall", "gray_wall"][i%3])
    plan.append(dict(graph=graph, seed=401+i, index=i, split="test"))

(root/"plan.json").write_text(json.dumps(plan, indent=2))
manifest = {}
for item in plan:
    name = "s%02d" % item["index"]
    graph = root/(name + ".json")
    out = root/name
    graph.write_text(json.dumps(item["graph"], indent=2))
    cmd = [sys.executable, "-m", "agentic_cap.scene_factory.pipeline", "--graph", str(graph),
           "--split", "test", "--seed", str(item["seed"]), "--out", str(out), "--preview"]
    with (root/(name+".log")).open("w") as f:
        rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT).returncode
    print(name, rc, flush=True)
    if rc == 0:
        manifest[name] = hashlib.sha256((out/"scene_spec.json").read_bytes()).hexdigest()
(root/"manifest.json").write_text(json.dumps(manifest, indent=2))
if len(manifest) != len(plan):
    sys.exit("Holdout preflight failed")
