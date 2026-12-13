"""Local Qwen -> constrained scene -> simulator -> RUA -> curated demonstration."""
import argparse
import json
from pathlib import Path
import random
import subprocess
import sys

import h5py
import numpy as np
import requests
from PIL import Image

from .asset_catalog import load_catalog
from .layout_solver import ALLOWED_DEST_ROLES, DESTINATION, compile_scene
from .kitchen import prepare
from ..video2sim_env import make_video2sim_adapter

ASSETS = Path("third_party/libero-pro/libero/libero/assets")
MODEL = "Qwen/Qwen3.8-27B-FP8"
OPTIONS = {
    "target": [
        "akita_black_bowl", "white_bowl", "red_bowl",
        "alphabet_soup", "tomato_sauce", "cream_cheese", "butter", "ketchup",
        "porcelain_mug", "white_yellow_mug", "red_coffee_mug", "moka_pot",
    ],
    "relation": ["on", "inside"],
    "destination": ["plate", "yellow_plate", "basket"],
    "cup": ["GlassCup006", "GlassCup008"],
    "honey": ["HoneyBottle003", "HoneyBottle007"],
    "extra": ["red_ramekin", "second_cup"],
    "table": ["table_light_wood", "martin_novak_wood_table", "ceramic", "marble_floor"],
    "wall": ["gray_wall", "stucco_wall", "dark_blue_wall", "cream-plaster"],
}
LEGACY_KEYS = {"relation", "cup", "honey", "extra", "table", "wall"}
DEST_ROLE = {"plate": "support", "yellow_plate": "support", "basket": "container"}


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def normalize_graph(graph):
    """Support both full multi-asset graphs and legacy 6-key graphs."""
    if not isinstance(graph, dict):
        raise ValueError("invalid scene fields")
    keys = set(graph)
    if keys == LEGACY_KEYS:
        rel = graph["relation"]
        if rel not in DESTINATION:
            raise ValueError("invalid scene choice: relation")
        graph = {**graph, "target": "akita_black_bowl", "destination": DESTINATION[rel]}
    return graph


def validate(graph):
    graph = normalize_graph(graph)
    if set(graph) != set(OPTIONS):
        raise ValueError("invalid scene fields")
    for key, allowed in OPTIONS.items():
        if graph[key] not in allowed:
            raise ValueError(f"invalid scene choice: {key}")
    if DEST_ROLE[graph["destination"]] != ALLOWED_DEST_ROLES[graph["relation"]]:
        raise ValueError(f"destination {graph['destination']} incompatible with relation {graph['relation']}")
    return graph


def propose(prompt, seed):
    schema = dict(type="object", additionalProperties=False, required=list(OPTIONS),
                  properties={k: dict(type="string", enum=v) for k, v in OPTIONS.items()})
    messages = [
        dict(
            role="system",
            content=(
                "Design a tabletop manipulation task. Pick target, relation ('on' with plate/yellow_plate, "
                "'inside' with basket), destination, background props and textures. Return only JSON. Choices: "
                + json.dumps(OPTIONS)
            ),
        ),
        dict(role="user", content=prompt),
    ]
    res = requests.post(
        "http://127.0.0.1:8000/v1/chat/completions",
        timeout=100,
        json=dict(
            model=MODEL,
            messages=messages,
            seed=seed,
            temperature=0.4,
            max_tokens=512,
            chat_template_kwargs={"enable_thinking": False},
            response_format=dict(type="json_schema", json_schema=dict(name="scene", schema=schema)),
        ),
    )
    if not res.ok:
        raise RuntimeError(res.text[:500])
    graph = json.loads(res.json()["choices"][0]["message"]["content"])
    return validate(graph)


def build(graph, seed, out, split):
    graph = validate(graph)
    catalog = load_catalog(ASSETS)
    props = [graph["cup"], graph["honey"]]
    props.append(next(k for k in OPTIONS["cup"] if k != graph["cup"]) if graph["extra"] == "second_cup" else "red_ramekin")
    for name in props:
        if name not in catalog:
            path, = Path("third_party/nvidia-kitchen").glob(f"*/{name}/model.xml")
            catalog[name] = dict(prepare(path, out / f"{name}.xml"), kitchen_mesh=True)
    scene = compile_scene(
        catalog,
        graph["relation"],
        seed,
        target=graph["target"],
        destination=graph["destination"],
        props=props,
        mirror=split == "test",
    )
    rng = random.Random(seed)
    textures = (ASSETS / "textures").resolve()
    scene["table"] = {"texture_path": str(textures / (graph["table"] + ".png"))}
    scene["appearance"] = dict(
        wall=str(textures / (graph["wall"] + ".png")),
        camera_delta=[rng.uniform(-0.009, 0.009) for _ in range(3)],
        brightness=rng.uniform(0.82, 1.12),
    )
    scene["split"] = split
    scene["scene_name"] += f"-{split}-{out.name}"
    write(out / "scene_spec.json", scene)
    return scene


def run(args, out, report):
    graph = propose(args.prompt, args.seed) if not args.graph else json.loads(args.graph.read_text())
    graph = validate(graph)
    write(out / "graph.json", graph)
    build(graph, args.seed, out, args.split)
    spec = out / "scene_spec.json"
    adapter = make_video2sim_adapter(spec, camera_width=960, camera_height=720)
    try:
        obs = adapter.reset("scene_factory:0", seed=args.seed)
        if adapter.check_success():
            raise ValueError("initial goal already satisfied")
        Image.fromarray(obs.cameras["agentview"].rgb).save(out / "preview.png")
        report["settled"] = True
        from .physics_gate import inspect_layout
        report["preflight"] = inspect_layout(adapter._env.env)
    finally:
        adapter.close()
    write(out / "report.json", report)
    if args.preview:
        return
    cmd = [
        "node", "scripts/linux/run-libero-pilot.mjs", "--factory-scene", str(spec),
        "--mode", "verified_v3", "--seeds", str(args.seed), "--max-decisions", "16",
        "--out", str(out / "pilot"), "--record-dataset",
    ]
    subprocess.run(cmd, check=True)
    arm = out / "pilot/arm_verified_v3"
    ep = json.loads((arm / f"ep_t0_s{args.seed}.json").read_text())
    report.update(
        public=ep["publicClaimedSuccess"],
        offline=ep["offlineSuccess"],
        status=ep["finalStatus"],
        episode=ep["episodeId"],
        decisions=ep.get("decisions"),
        wall_sec=ep.get("wallSec"),
    )
    if not (report["public"] and report["offline"] and report["status"] == "completed_verified"):
        report["rejected"] = "task verification"
        return
    raw = arm / "runtime-records" / ep["episodeId"] / "demo_trajectory.h5"
    with h5py.File(raw) as f:
        ticks = f["ticks"][:]
        n = len(ticks)
        if n < 30 or np.any(np.diff(ticks) <= 0):
            raise ValueError("invalid trajectory ticks")
        for key, shape in [("actions", (n, 8)), ("delta_eef_xyz", (n, 3)), ("obs/tcp_xyz", (n, 3))]:
            if f[key].shape != shape or not np.isfinite(f[key][:]).all():
                raise ValueError(key)
        idx = np.diff(ticks) == 1
        np.testing.assert_allclose(f["delta_eef_xyz"][:-1][idx], np.diff(f["obs/tcp_xyz"][:], axis=0)[idx], atol=1e-7)
        report["raw_steps"] = n
    if args.split == "train":
        dest = out / "candidate.h5"
        subprocess.run(
            [sys.executable, "scripts/linux/build-curation-dataset.py", "--runs", str(arm), "--out", str(dest)],
            check=True,
        )
        with h5py.File(dest) as f:
            demo = f["data/demo_0"]
            for key in ("obs/agentview_rgb", "obs/wrist_rgb", "obs/qpos", "obs/gripper_pos", "obs/tcp_xyz", "delta_eef_xyz"):
                if len(demo[key]) != len(demo["actions"]) or not np.isfinite(demo[key][:]).all():
                    raise ValueError(f"invalid curated channel {key}")
            report["curated_steps"] = len(demo["actions"])
        dest.rename(out / "curated.h5")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--split", choices=["train", "test"], default="train")
    ap.add_argument("--preview", action="store_true")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--prompt")
    src.add_argument("--graph", type=Path)
    args = ap.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    report = dict(
        graph_source=str(args.graph) if args.graph else "llm",
        seed=args.seed,
        prompt=args.prompt,
        split=args.split,
        model=MODEL if args.prompt else None,
    )
    try:
        run(args, out, report)
    except Exception as exc:
        report["error"] = str(exc)[:500]
        raise
    finally:
        write(out / "report.json", report)
        print(report)


if __name__ == "__main__":
    main()
