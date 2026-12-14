"""Environment-Use Agent (EUA): Local Qwen 27B structured tool-calling to create,
modify, and physically validate hybrid MuJoCo manipulation scenes (Procedural + LIBERO)."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import requests
from PIL import Image

from ..video2sim_env import make_video2sim_adapter
from .domain_randomization import apply_dr_to_scene, sample_progressive_dr
from .hybrid_catalog import HybridAssetEngine
from .layout_solver import compile_scene
from .physics_gate import check_success, inspect_layout
from .procedural_assets import (
    create_bowl,
    create_box,
    create_cylinder_can,
    create_mug,
    create_tray,
)

DEFAULT_VLLM_URL = "http://127.0.0.1:8000/v1/chat/completions"
DEFAULT_MODEL = "Qwen/Qwen3.8-27B-FP8"

DESIGN_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["procedural_assets", "target_id", "destination_id", "relation", "extra_libero_props", "rationale"],
    "properties": {
        "rationale": {"type": "string"},
        "relation": {"type": "string", "enum": ["on", "inside"]},
        "target_id": {"type": "string"},
        "destination_id": {"type": "string"},
        "extra_libero_props": {
            "type": "array",
            "items": {"type": "string", "enum": ["red_ramekin", "alphabet_soup", "tomato_sauce", "butter", "cream_cheese", "porcelain_mug"]},
        },
        "procedural_assets": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["tool", "name", "visual_name", "material", "color_rgb", "dims_mm"],
                "properties": {
                    "tool": {"type": "string", "enum": ["create_mug", "create_bowl", "create_box", "create_tray", "create_cylinder_can"]},
                    "name": {"type": "string"},
                    "visual_name": {"type": "string"},
                    "material": {"type": "string", "enum": ["ceramic", "wood", "metal", "plastic", "cardboard"]},
                    "color_rgb": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
                    "dims_mm": {
                        "type": "object",
                        "properties": {
                            "diameter": {"type": "number"},
                            "width": {"type": "number"},
                            "depth": {"type": "number"},
                            "height": {"type": "number"},
                            "rim_height": {"type": "number"},
                            "wall_thickness": {"type": "number"},
                            "handle_depth": {"type": "number"},
                        },
                    },
                },
            },
        },
    },
}


def propose_hybrid_scene(
    prompt: str,
    *,
    seed: int = 1,
    vllm_url: str = DEFAULT_VLLM_URL,
    model: str = DEFAULT_MODEL,
) -> dict[str, Any]:
    """Ask local Qwen to design procedural assets + hybrid scene composition as strict JSON."""
    sys_msg = (
        "You are an Environment-Use Agent designing physically valid MuJoCo tabletop scenes for a Franka Panda arm "
        "(max gripper opening 80mm). You can create procedural assets using tools: "
        "create_mug (diameter 55-100mm, height 65-120mm, handle_depth 15-30mm), "
        "create_bowl (diameter 75-125mm, height 35-65mm), "
        "create_box (width 40-85mm, depth 35-65mm, height 25-80mm), "
        "create_cylinder_can (diameter 42-66mm, height 55-115mm), "
        "create_tray (width 140-220mm, depth 130-190mm, rim_height 15-35mm; role=support). "
        "You can also reference existing LIBERO supports/containers: 'plate', 'yellow_plate', 'basket'. "
        "IMPORTANT: relation='on' requires destination role='support' (plate, yellow_plate, or a procedural create_tray); "
        "relation='inside' requires destination='basket'. "
        "target_id MUST be graspable (create_mug/bowl/box/can or LIBERO graspable). "
        "All unused procedural assets are placed on the table as distractors. At most three distractors total. "
        "Use unique lowercase snake_case identifiers. Use only the dimensions listed for each tool. "
        "color_rgb values must be in [0.0, 1.0]. Return ONLY valid JSON matching the schema."
    )
    res = requests.post(
        vllm_url,
        timeout=90,
        json={
            "model": model,
            "messages": [
                {"role": "system", "content": sys_msg},
                {"role": "user", "content": prompt},
            ],
            "seed": seed,
            "temperature": 0.35,
            "max_tokens": 1024,
            "chat_template_kwargs": {"enable_thinking": False},
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "hybrid_scene_design", "schema": DESIGN_SCHEMA},
            },
        },
    )
    if not res.ok:
        raise RuntimeError(f"vLLM error {res.status_code}: {res.text[:400]}")
    return json.loads(res.json()["choices"][0]["message"]["content"])


# Millimetres. Reject unsupported arguments before creating files.
_DIMENSIONS = {
    "create_mug": dict(diameter=(55, 115), height=(60, 145), wall_thickness=(4, 12), handle_depth=(15, 30)),
    "create_bowl": dict(diameter=(70, 145), height=(32, 80), wall_thickness=(4, 12)),
    "create_box": dict(width=(30, 110), depth=(30, 72), height=(20, 120)),
    "create_tray": dict(width=(120, 260), depth=(120, 220), rim_height=(12, 60), wall_thickness=(5, 14)),
    "create_cylinder_can": dict(diameter=(36, 68), height=(45, 130)),
}


def declared_props(design, catalog):
    """Account for every explicitly requested asset before filling free DR slots."""
    names = set(catalog)
    goal = {design["target_id"], design["destination_id"]}
    props = list(design.get("extra_libero_props") or [])
    if len(set(props)) != len(props) or set(props) & goal or not set(props) <= names:
        raise ValueError("invalid or duplicate LIBERO prop")
    for item in design.get("procedural_assets", []):
        name = item["name"]
        if not re.fullmatch("[a-z][a-z0-9_]{0,63}", name) or name in names:
            raise ValueError(f"invalid or duplicate asset ID: {name}")
        names.add(name)
        limits = _DIMENSIONS.get(item["tool"])
        if not limits:
            raise ValueError("unknown procedural tool")
        for key, v in (item.get("dims_mm") or {}).items():
            if key not in limits or type(v) not in (int, float) or not limits[key][0] <= v <= limits[key][1]:
                raise ValueError(f"invalid dimension {name}.{key}")
        if item.get("material", "ceramic") not in ("ceramic", "wood", "metal", "plastic", "cardboard"):
            raise ValueError("unsupported material")
        rgb = item["color_rgb"]
        if len(rgb) != 3 or not all(type(v) in (int, float) and 0 <= v <= 1 for v in rgb):
            raise ValueError("invalid RGB")
        if name not in goal:
            props.append(name)
    if len(goal) != 2 or not goal <= names or len(props) > 3:
        raise ValueError("expected distinct known goal IDs and at most three explicit props")
    return props


def build_and_validate_hybrid_scene(
    design: dict[str, Any],
    *,
    libero_assets_root: str | Path,
    out_dir: str | Path,
    seed: int = 1,
    dr_level: int = 3,
    split: str = "train",
) -> dict[str, Any]:
    """Execute Qwen's procedural asset calls, merge with LIBERO assets in HybridAssetEngine,
    apply Progressive DR, compile scene_spec.json, and run MuJoCo physical settling + IK validation."""
    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    engine = HybridAssetEngine(libero_assets_root, out / "assets")

    props = declared_props(design, engine.catalog)
    created_specs = []
    for item in design.get("procedural_assets", []):
        tool = item["tool"]
        name = item["name"]
        dims = item.get("dims_mm") or {}
        rgba = tuple(item["color_rgb"]) + (1.0,)
        mat = item.get("material", "ceramic")
        vname = item.get("visual_name") or name.replace("_", " ")
        if tool == "create_mug":
            spec = create_mug(
                out / "assets", name=name, visual_name=vname, material=mat, color_rgba=rgba,
                diameter=float(dims.get("diameter", 78)) / 1000.0,
                height=float(dims.get("height", 90)) / 1000.0,
                wall_thickness=float(dims.get("wall_thickness", 6)) / 1000.0,
                handle_depth=float(dims.get("handle_depth", 22)) / 1000.0,
            )
        elif tool == "create_bowl":
            spec = create_bowl(
                out / "assets", name=name, visual_name=vname, material=mat, color_rgba=rgba,
                diameter=float(dims.get("diameter", 100)) / 1000.0,
                height=float(dims.get("height", 48)) / 1000.0,
                wall_thickness=float(dims.get("wall_thickness", 6)) / 1000.0,
            )
        elif tool == "create_box":
            spec = create_box(
                out / "assets", name=name, visual_name=vname, material=mat, color_rgba=rgba,
                width=float(dims.get("width", 60)) / 1000.0,
                depth=float(dims.get("depth", 44)) / 1000.0,
                height=float(dims.get("height", 55)) / 1000.0,
            )
        elif tool == "create_cylinder_can":
            spec = create_cylinder_can(
                out / "assets", name=name, visual_name=vname, material=mat, color_rgba=rgba,
                diameter=float(dims.get("diameter", 58)) / 1000.0,
                height=float(dims.get("height", 82)) / 1000.0,
            )
        elif tool == "create_tray":
            spec = create_tray(
                out / "assets", name=name, visual_name=vname, material=mat, color_rgba=rgba,
                width=float(dims.get("width", 180)) / 1000.0,
                depth=float(dims.get("depth", 150)) / 1000.0,
                rim_height=float(dims.get("rim_height", 22)) / 1000.0,
                wall_thickness=float(dims.get("wall_thickness", 8)) / 1000.0,
            )
        else:
            raise ValueError(f"Unsupported procedural tool: {tool}")
        engine.register(spec)
        created_specs.append(spec.to_catalog_entry())

    target_id = design["target_id"]
    dest_id = design["destination_id"]
    rel = design["relation"]

    dr = sample_progressive_dr(
        seed=seed, level=dr_level, split=split,
        target=target_id, destination=dest_id, relation=rel,
        src_label=engine.catalog[target_id]["visual_name"],
        dst_label=engine.catalog[dest_id]["visual_name"],
    )
    all_props = list(props)
    for p in dr["clutter_props"]:
        if len(all_props) == 3:
            break
        if p in engine.catalog and p not in (target_id, dest_id) and p not in all_props:
            all_props.append(p)

    scene = compile_scene(
        engine.catalog, rel, seed,
        target=target_id, destination=dest_id, props=all_props, mirror=(split == "test"),
    )
    scene = apply_dr_to_scene(scene, dr)
    scene["hybrid_sources"] = engine.summary()
    scene["eua_rationale"] = design.get("rationale", "")

    spec_path = out / "scene_spec.json"
    spec_path.write_text(json.dumps(scene, indent=2), encoding="utf-8")
    (out / "design.json").write_text(json.dumps(design, indent=2), encoding="utf-8")

    return {
        **validate_scene_spec(spec_path),
        "created_procedural_assets": len(created_specs),
        "hybrid_sources": engine.summary(),
        "dr_level": dr_level,
    }


def validate_scene_spec(spec_path: Path) -> dict[str, Any]:
    """Check the exact saved scene, including any edits, before policy execution."""
    scene = json.loads(spec_path.read_text(encoding="utf-8"))
    if scene["schema"] != "scene_factory.v1":
        raise ValueError("expected a factory scene")
    seed = scene["seed"]
    adapter = make_video2sim_adapter(spec_path, camera_width=640, camera_height=480)
    try:
        obs = adapter.reset("scene_factory:0", seed=seed)
        env = adapter._env.env
        if set(env._v2s_body_ids) != {obj["id"] for obj in scene["objects"]}:
            raise ValueError("scene and simulated object IDs disagree")
        if check_success(env):
            raise ValueError("goal already satisfied at reset")
        preflight = inspect_layout(env)
        preview_path = spec_path.parent / "preview.png"
        Image.fromarray(obs.cameras["agentview"].rgb).save(preview_path)
    finally:
        adapter.close()

    return {
        "scene_spec_path": str(spec_path),
        "preview_path": str(preview_path),
        "settled": True,
        "preflight": preflight,
        "initial_success": False,
        "bodies": [obj["id"] for obj in scene["objects"]],
    }
