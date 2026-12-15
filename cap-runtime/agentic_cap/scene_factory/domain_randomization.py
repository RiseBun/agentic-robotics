"""RoboTwin 2.0鈥搒tyle 5-Axis Visual Domain Randomization + Physics Dynamics DR.

Axes:
  1. Clutter: 1-4 background distractors
  2. Lighting: diffuse brightness, warm/cool color tint, ambient scale, light position jitter
  3. Background & Camera: disjoint train/test tabletop & wall texture pools + camera pose jitter
  4. Tabletop Height: randomized table_offset[2] (with disjoint OOD holdout range)
  5. Language Diversity: 8 natural-language paraphrases per (target, relation, destination)
  + Physics Dynamics DR: geom friction scale, object body mass scale, control action delay jitter
"""
from __future__ import annotations

import random
from pathlib import Path
from typing import Any

try:
    import robosuite
except ImportError:
    robosuite = None

ROBOSUITE_TEXTURES = (Path(robosuite.__file__).resolve().parent / "models/assets/textures" if robosuite is not None else Path("/nonexistent/robosuite/textures"))

TRAIN_TABLE_TEXTURES = [
    "light-wood.png",
    "dark-wood.png",
    "wood-tiles.png",
    "wood-varnished-panels.png",
    "ceramic.png",
    "gray-woodgrain.png",
    "steel-scratched.png",
    "blue-wood.png",
]
HOLDOUT_TABLE_TEXTURES = [
    "red-wood.png",
    "green-wood.png",
    "steel-brushed.png",
    "light-gray-floor-tile.png",
]

TRAIN_WALL_TEXTURES = [
    "light-gray-plaster.png",
    "cream-plaster.png",
    "gray-plaster.png",
    "white-plaster.png",
    "gray-felt.png",
]
HOLDOUT_WALL_TEXTURES = [
    "yellow-plaster.png",
    "pink-plaster.png",
    "white-bricks.png",
]

LANGUAGE_TEMPLATES = [
    "Pick the {src} and place it {rel} the {dst}",
    "Pick up the {src} and put it {rel} the {dst}",
    "Grab the {src} and set it {rel} the {dst}",
    "Lift the {src} and move it {rel} the {dst}",
    "Take the {src} and place it {rel} the {dst}",
    "Grasp the {src} and position it {rel} the {dst}",
    "Move the {src} {rel} the {dst}",
    "Put the {src} {rel} the {dst}",
]

DISTRACTOR_POOL = [
    "red_ramekin",
    "butter",
    "cream_cheese",
    "chocolate_pudding",
    "white_bowl",
    "red_bowl",
    "porcelain_mug",
    "tomato_sauce",
]


def _resolve_texture(filename: str) -> str:
    p = (ROBOSUITE_TEXTURES / filename).resolve()
    if not p.exists():
        raise FileNotFoundError(f"missing robosuite texture: {p}")
    return str(p)


def sample_dr_config(
    seed: int,
    *,
    split: str = "train",
    enable_dr: bool = True,
    target: str = "akita_black_bowl",
    destination: str = "plate",
    relation: str = "on",
    src_label: str = "black bowl",
    dst_label: str = "plate",
) -> dict[str, Any]:
    """Deterministically sample 5-Axis Visual DR + Physics Dynamics DR."""
    rng = random.Random(seed * 9973 + (17 if split == "test" else 3))

    if not enable_dr:
        # Baseline (No-DR) fixed tabletop, lighting, height, language, default physics
        return {
            "enabled": False,
            "split": split,
            "clutter_props": ["red_ramekin"],
            "table": {
                "full_size": [1.0, 1.0, 0.05],
                "offset": [0.0, 0.0, 0.80],
                "texture_path": _resolve_texture("light-wood.png"),
            },
            "appearance": {
                "wall": _resolve_texture("light-gray-plaster.png"),
                "camera_delta": [0.0, 0.0, 0.0],
                "camera_euler_deg": [0.0, 0.0, 0.0],
                "brightness": 1.0,
                "rgb_tint": [1.0, 1.0, 1.0],
                "ambient_scale": 1.0,
                "light_pos_delta": [0.0, 0.0, 0.0],
            },
            "physics_dr": {
                "geom_friction_scale": 1.0,
                "body_mass_scale": 1.0,
                "action_delay_ticks": 0,
            },
            "task_language": LANGUAGE_TEMPLATES[0].format(src=src_label, rel=relation, dst=dst_label),
        }

    # Axis 1: Clutter (1 to 3 distractors that don't collide with target/destination)
    avail = [d for d in DISTRACTOR_POOL if d not in (target, destination)]
    n_clutter = rng.randint(1, 3)
    clutter_props = rng.sample(avail, k=min(n_clutter, len(avail)))

    # Axis 2: Lighting (diffuse brightness, color temp tint, ambient, position jitter)
    brightness = round(rng.uniform(0.68, 1.32), 4)
    warmth = rng.uniform(-0.10, 0.10)
    rgb_tint = [round(1.0 + warmth, 4), 1.0, round(1.0 - warmth, 4)]
    ambient_scale = round(rng.uniform(0.75, 1.35), 4)
    light_pos_delta = [round(rng.uniform(-0.30, 0.30), 4) for _ in range(3)]

    # Axis 3: Background & Camera (strictly disjoint train vs holdout texture pools!)
    table_pool = HOLDOUT_TABLE_TEXTURES if split == "test" else TRAIN_TABLE_TEXTURES
    wall_pool = HOLDOUT_WALL_TEXTURES if split == "test" else TRAIN_WALL_TEXTURES
    table_tex = _resolve_texture(rng.choice(table_pool))
    wall_tex = _resolve_texture(rng.choice(wall_pool))
    camera_delta = [round(rng.uniform(-0.020, 0.020), 4) for _ in range(3)]
    camera_euler_deg = [round(rng.uniform(-1.8, 1.8), 3) for _ in range(3)]

    # Axis 4: Tabletop height (train: [0.77, 0.83]; holdout OOD: low [0.755, 0.768] or high [0.832, 0.845])
    if split == "test":
        table_z = round(rng.choice([rng.uniform(0.755, 0.768), rng.uniform(0.832, 0.845)]), 4)
    else:
        table_z = round(rng.uniform(0.772, 0.828), 4)

    # Axis 5: Language diversity
    task_language = rng.choice(LANGUAGE_TEMPLATES).format(src=src_label, rel=relation, dst=dst_label)

    # Physics Dynamics DR
    physics_dr = {
        "geom_friction_scale": round(rng.uniform(0.60, 1.45), 4),
        "body_mass_scale": round(rng.uniform(0.65, 1.70), 4),
        "action_delay_ticks": rng.choice([0, 0, 1]),
    }

    return {
        "enabled": True,
        "split": split,
        "clutter_props": clutter_props,
        "table": {
            "full_size": [1.0, 1.0, 0.05],
            "offset": [0.0, 0.0, table_z],
            "texture_path": table_tex,
        },
        "appearance": {
            "wall": wall_tex,
            "camera_delta": camera_delta,
            "camera_euler_deg": camera_euler_deg,
            "brightness": brightness,
            "rgb_tint": rgb_tint,
            "ambient_scale": ambient_scale,
            "light_pos_delta": light_pos_delta,
        },
        "physics_dr": physics_dr,
        "task_language": task_language,
    }


def apply_dr_to_scene(
    scene: dict[str, Any],
    dr_cfg: dict[str, Any],
) -> dict[str, Any]:
    """Attach 5-Axis Visual DR + Physics DR fields onto a compiled scene_spec dict."""
    out = dict(scene)
    out["table"] = dict(dr_cfg["table"])
    out["appearance"] = dict(dr_cfg["appearance"])
    out["physics_dr"] = dict(dr_cfg["physics_dr"])
    out["task_language"] = dr_cfg["task_language"]
    out["dr_enabled"] = bool(dr_cfg["enabled"])
    out["split"] = dr_cfg["split"]
    return out


def sample_progressive_dr(
    seed: int,
    *,
    level: int = 2,
    split: str = "train",
    target: str = "akita_black_bowl",
    destination: str = "plate",
    relation: str = "on",
    src_label: str = "black bowl",
    dst_label: str = "plate",
) -> dict[str, Any]:
    """Progressive Domain Randomization (Level 0 -> Level 5) to avoid low-data over-randomization:
      L0: Fixed background, fixed height, fixed physics, fixed language (learn basic pick-place)
      L1: Spatial layout randomization only (clutter=0, fixed visual/physics)
      L2: + Visual/Material/Lighting/Camera/Language DR
      L3: + Geometry DR parameters (for procedural diameter/height/wall/handle variation)
      L4: + Physics Dynamics DR (friction, mass, action delay) + Perturbation-Recovery
      L5: Full OOD (all axes + novel object & task combinations)
    """
    lvl = int(max(0, min(5, level)))
    rng = random.Random(seed * 7919 + lvl * 131 + (17 if split == "test" else 3))

    if lvl <= 1:
        cfg = sample_dr_config(
            seed, split=split, enable_dr=False,
            target=target, destination=destination, relation=relation,
            src_label=src_label, dst_label=dst_label,
        )
        cfg["dr_level"] = lvl
        cfg["clutter_props"] = [] if lvl == 0 else ["red_ramekin"]
        cfg["geometry_dr"] = {"enabled": False}
        cfg["recovery_prob"] = 0.0
        return cfg

    cfg = sample_dr_config(
        seed, split=split, enable_dr=True,
        target=target, destination=destination, relation=relation,
        src_label=src_label, dst_label=dst_label,
    )
    cfg["dr_level"] = lvl
    if lvl == 2:
        # Visual/Material/Lighting/Camera/Language DR only; keep table height & physics nominal
        cfg["table"]["offset"] = [0.0, 0.0, 0.80]
        cfg["physics_dr"] = {"geom_friction_scale": 1.0, "body_mass_scale": 1.0, "action_delay_ticks": 0}
        cfg["geometry_dr"] = {"enabled": False}
        cfg["recovery_prob"] = 0.0
    elif lvl == 3:
        # + Geometry DR (keep physics nominal)
        cfg["physics_dr"] = {"geom_friction_scale": 1.0, "body_mass_scale": 1.0, "action_delay_ticks": 0}
        cfg["geometry_dr"] = {
            "enabled": True,
            "diameter_scale": round(rng.uniform(0.85, 1.18), 3),
            "height_scale": round(rng.uniform(0.82, 1.22), 3),
            "wall_scale": round(rng.uniform(0.85, 1.25), 3),
        }
        cfg["recovery_prob"] = 0.20
    else:
        # Level 4 & Level 5: Full Visual + Geometry + Physics DR + Active Perturbation-Recovery
        cfg["geometry_dr"] = {
            "enabled": True,
            "diameter_scale": round(rng.uniform(0.80, 1.22), 3),
            "height_scale": round(rng.uniform(0.80, 1.28), 3),
            "wall_scale": round(rng.uniform(0.80, 1.30), 3),
        }
        cfg["recovery_prob"] = 0.45 if lvl == 4 else 0.55
    return cfg
