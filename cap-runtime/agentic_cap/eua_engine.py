"""Environment-Use Agent (EUA) Engine:
  1. StatefulSceneEditor (SceneSmith-inspired incremental edit, checkpoint & rollback)
  2. Multi-Turn Designer <-> Physics Critic Repair Loop (SAGE-inspired closed-loop audit)
  3. Physical Counterfactual Forker (controlled single-factor interventions do(f_i = base))
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import requests
from PIL import Image

from .eua_rua_protocol import EnvContract
from .scene_factory.domain_randomization import (
    ROBOSUITE_TEXTURES,
    apply_dr_to_scene,
    sample_progressive_dr,
)
from .scene_factory.env_agent import DEFAULT_MODEL, DEFAULT_VLLM_URL, DESIGN_SCHEMA
from .scene_factory.hybrid_catalog import HybridAssetEngine
from .scene_factory.layout_solver import compile_scene
from .scene_factory.physics_gate import inspect_layout
from .scene_factory.procedural_assets import (
    create_bowl,
    create_box,
    create_cylinder_can,
    create_drawer_cabinet,
    create_mug,
    create_partition_wall,
    create_shelf,
    create_tray,
)
from .video2sim_env import make_video2sim_adapter

# Extend EUA schema with non-flat 3D fixtures!
EUA_FULL_SCHEMA = copy.deepcopy(DESIGN_SCHEMA)
EUA_FULL_SCHEMA["properties"]["fixtures"] = {
    "type": "array",
    "items": {
        "type": "object",
        "additionalProperties": False,
        "required": ["tool", "name", "world_xy", "yaw_rad", "dims_mm"],
        "properties": {
            "tool": {"type": "string", "enum": ["create_shelf", "create_partition_wall", "create_drawer_cabinet"]},
            "name": {"type": "string"},
            "world_xy": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2},
            "yaw_rad": {"type": "number"},
            "material": {"type": "string", "enum": ["wood", "metal", "plastic", "ceramic"]},
            "color_rgb": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
            "dims_mm": {
                "type": "object",
                "properties": {
                    "width": {"type": "number"},
                    "depth": {"type": "number"},
                    "height": {"type": "number"},
                    "tier_height": {"type": "number"},
                    "thickness": {"type": "number"},
                },
            },
        },
    },
}


class StatefulSceneEditor:
    """SceneSmith-inspired stateful scene editor with checkpoint/rollback & live MuJoCo physics validation."""

    def __init__(self, libero_assets_root: str | Path, work_dir: str | Path, *, seed: int = 1):
        self.libero_root = Path(libero_assets_root).resolve()
        self.work_dir = Path(work_dir).resolve()
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.seed = int(seed)
        self.engine = HybridAssetEngine(self.libero_root, self.work_dir / "assets")
        self.fixtures: list[dict[str, Any]] = []
        self.extra_props: list[str] = []
        self.target_id: str = "akita_black_bowl"
        self.destination_id: str = "plate"
        self.relation: str = "on"
        self.dr_level: int = 2
        self.split: str = "train"
        self.checkpoints: list[dict[str, Any]] = []

    def checkpoint(self) -> int:
        snap = {
            "fixtures": copy.deepcopy(self.fixtures),
            "extra_props": list(self.extra_props),
            "target_id": self.target_id,
            "destination_id": self.destination_id,
            "relation": self.relation,
            "dr_level": self.dr_level,
        }
        self.checkpoints.append(snap)
        return len(self.checkpoints) - 1

    def rollback(self, idx: int = -1) -> None:
        snap = self.checkpoints[idx]
        self.fixtures = copy.deepcopy(snap["fixtures"])
        self.extra_props = list(snap["extra_props"])
        self.target_id = snap["target_id"]
        self.destination_id = snap["destination_id"]
        self.relation = snap["relation"]
        self.dr_level = snap["dr_level"]

    def add_procedural_object(self, spec_cfg: dict[str, Any]) -> str:
        tool = spec_cfg["tool"]
        name = "".join(c if (c.isalnum() or c == "_") else "_" for c in spec_cfg["name"].strip()) or tool
        dims = spec_cfg.get("dims_mm") or {}
        rgba = tuple(float(max(0.0, min(1.0, v))) for v in (spec_cfg.get("color_rgb") or [0.7, 0.4, 0.3])[:3]) + (1.0,)
        mat = spec_cfg.get("material", "ceramic")
        vname = spec_cfg.get("visual_name") or name.replace("_", " ")
        asset_dir = self.work_dir / "assets"
        if tool == "create_mug":
            sp = create_mug(asset_dir, name=name, visual_name=vname, material=mat, color_rgba=rgba,
                            diameter=float(dims.get("diameter", 78)) / 1000.0,
                            height=float(dims.get("height", 90)) / 1000.0,
                            handle_depth=float(dims.get("handle_depth", 22)) / 1000.0)
        elif tool == "create_bowl":
            sp = create_bowl(asset_dir, name=name, visual_name=vname, material=mat, color_rgba=rgba,
                             diameter=float(dims.get("diameter", 100)) / 1000.0,
                             height=float(dims.get("height", 48)) / 1000.0)
        elif tool == "create_box":
            sp = create_box(asset_dir, name=name, visual_name=vname, material=mat, color_rgba=rgba,
                            width=float(dims.get("width", 60)) / 1000.0,
                            depth=float(dims.get("depth", 44)) / 1000.0,
                            height=float(dims.get("height", 55)) / 1000.0)
        elif tool == "create_cylinder_can":
            sp = create_cylinder_can(asset_dir, name=name, visual_name=vname, material=mat, color_rgba=rgba,
                                     diameter=float(dims.get("diameter", 58)) / 1000.0,
                                     height=float(dims.get("height", 85)) / 1000.0)
        elif tool == "create_tray":
            sp = create_tray(asset_dir, name=name, visual_name=vname, material=mat, color_rgba=rgba,
                             width=float(dims.get("width", 180)) / 1000.0,
                             depth=float(dims.get("depth", 150)) / 1000.0,
                             rim_height=float(dims.get("rim_height", 22)) / 1000.0)
        else:
            raise ValueError(f"Unsupported procedural object tool: {tool}")
        self.engine.register(sp)
        return sp.id

    def add_fixture(self, fix_cfg: dict[str, Any]) -> str:
        tool = fix_cfg["tool"]
        name = "".join(c if (c.isalnum() or c == "_") else "_" for c in fix_cfg["name"].strip()) or tool
        dims = fix_cfg.get("dims_mm") or {}
        rgba = tuple(float(max(0.0, min(1.0, v))) for v in (fix_cfg.get("color_rgb") or [0.65, 0.46, 0.28])[:3]) + (1.0,)
        mat = fix_cfg.get("material", "wood")
        asset_dir = self.work_dir / "assets"
        if tool == "create_shelf":
            sp = create_shelf(asset_dir, name=name, material=mat, color_rgba=rgba,
                              width=float(dims.get("width", 240)) / 1000.0,
                              depth=float(dims.get("depth", 130)) / 1000.0,
                              tier_height=float(dims.get("tier_height", 110)) / 1000.0)
        elif tool == "create_partition_wall":
            sp = create_partition_wall(asset_dir, name=name, material=mat, color_rgba=rgba,
                                       width=float(dims.get("width", 200)) / 1000.0,
                                       thickness=float(dims.get("thickness", 18)) / 1000.0,
                                       height=float(dims.get("height", 95)) / 1000.0)
        elif tool == "create_drawer_cabinet":
            sp = create_drawer_cabinet(asset_dir, name=name, material=mat, color_rgba=rgba,
                                       width=float(dims.get("width", 210)) / 1000.0,
                                       depth=float(dims.get("depth", 160)) / 1000.0,
                                       height=float(dims.get("height", 130)) / 1000.0)
        else:
            raise ValueError(f"Unsupported fixture tool: {tool}")
        entry = self.engine.register(sp)
        wx, wy = float(fix_cfg["world_xy"][0]), float(fix_cfg["world_xy"][1])
        # Keep fixtures clear of the Panda robot base (x <= -0.35) and camera view
        wx = float(max(-0.28, min(0.32, wx)))
        wy = float(max(-0.36, min(0.36, wy)))
        f_entry = dict(entry, world_xy=[wx, wy], yaw_rad=float(fix_cfg.get("yaw_rad", 0.0)), spawn_z_offset=0.001)
        self.fixtures.append(f_entry)
        return sp.id

    def compile_and_validate(
        self,
        *,
        scene_id: str,
        targeted_hypothesis: str = "",
        collection_mode: str = "rua_live",
        rationale: str = "",
    ) -> tuple[EnvContract, Path]:
        dr = sample_progressive_dr(
            seed=self.seed,
            level=self.dr_level,
            split=self.split,
            target=self.target_id,
            destination=self.destination_id,
            relation=self.relation,
            src_label=self.engine.catalog[self.target_id]["visual_name"],
            dst_label=self.engine.catalog[self.destination_id]["visual_name"],
        )
        props = []
        for p in self.extra_props + dr["clutter_props"]:
            if p in self.engine.catalog and p not in (self.target_id, self.destination_id) and p not in props:
                if self.engine.catalog[p].get("role") != "fixture":
                    props.append(p)
        scene = compile_scene(
            self.engine.catalog, self.relation, self.seed,
            target=self.target_id, destination=self.destination_id, props=props[:2], mirror=(self.split == "test"),
        )
        scene = apply_dr_to_scene(scene, dr)
        scene["fixtures"] = copy.deepcopy(self.fixtures)
        scene["hybrid_sources"] = self.engine.summary()
        scene["eua_rationale"] = rationale

        # Check fixture-object XY clearance before launching MuJoCo
        for obj in scene["objects"]:
            ox, oy = obj["world_xy"]
            orad = float(obj["radius"])
            for fix in scene["fixtures"]:
                fx, fy = fix["world_xy"]
                frad = float(fix["radius"])
                if ((ox - fx) ** 2 + (oy - fy) ** 2) ** 0.5 < (orad + frad * 0.72):
                    raise ValueError(
                        f"Fixture {fix['id']} at ({fx:.2f},{fy:.2f}) collides with object {obj['id']} at ({ox:.2f},{oy:.2f}). "
                        "Move fixture to the back/side perimeter (|x| >= 0.22 or |y| >= 0.28)."
                    )

        spec_path = self.work_dir / f"{scene_id}_spec.json"
        spec_path.write_text(json.dumps(scene, indent=2), encoding="utf-8")

        adapter = make_video2sim_adapter(spec_path, camera_width=640, camera_height=480)
        try:
            obs = adapter.reset("scene_factory:0", seed=self.seed)
            preflight = inspect_layout(adapter._env.env)
            preview_path = self.work_dir / f"{scene_id}_preview.png"
            Image.fromarray(obs.cameras["agentview"].rgb).save(preview_path)
        finally:
            adapter.close()

        contract = EnvContract(
            scene_id=scene_id,
            scene_spec_path=str(spec_path),
            task_language=scene["task_language"],
            seed=self.seed,
            curriculum_level=self.dr_level,
            targeted_hypothesis=targeted_hypothesis or rationale,
            collection_mode=collection_mode,
            recovery_prob=float(dr.get("recovery_prob", 0.35)),
            physics_validated=True,
            preflight_stats=preflight,
            fixtures=[f["id"] for f in self.fixtures],
            procedural_assets=[k for k, v in self.engine.catalog.items() if v.get("source") == "procedural"],
        )
        return contract, preview_path


def design_scene_with_critic_loop(
    prompt: str,
    *,
    libero_assets_root: str | Path,
    work_dir: str | Path,
    scene_id: str = "eua_scene_01",
    seed: int = 1,
    dr_level: int = 3,
    collection_mode: str = "rua_live",
    max_repairs: int = 2,
    vllm_url: str = DEFAULT_VLLM_URL,
    model: str = DEFAULT_MODEL,
) -> dict[str, Any]:
    """SAGE + SceneSmith inspired multi-turn Designer <-> Physics Critic self-repair loop."""
    sys_msg = (
        "You are an Environment-Use Agent (EUA) designing non-flat 3D MuJoCo tabletop scenes for a Franka Panda robot. "
        "Available manipuland tools: create_mug, create_bowl, create_box, create_cylinder_can, create_tray (role=support). "
        "Available non-flat 3D fixture tools (welded to tabletop): create_shelf, create_partition_wall, create_drawer_cabinet. "
        "IMPORTANT PLACEMENT RULES FOR FIXTURES: Manipulands spawn in x in [-0.09, 0.09], y in [-0.20, 0.20]. "
        "Place shelves or drawer cabinets on the perimeter (e.g. world_xy=[0.24, 0.28] or [0.24, -0.28] or [-0.24, 0.28]) "
        "so they create a realistic non-flat 3D kitchen/shelf workspace WITHOUT colliding with target/destination or blocking agentview camera! "
        "relation='on' requires destination='plate'|'yellow_plate'|procedural tray; relation='inside' requires 'basket'. "
        "Return ONLY valid JSON matching the schema."
    )
    messages = [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": prompt},
    ]
    history = []
    for attempt in range(max_repairs + 1):
        res = requests.post(
            vllm_url,
            timeout=90,
            json={
                "model": model,
                "messages": messages,
                "seed": seed + attempt,
                "temperature": 0.3,
                "max_tokens": 1200,
                "chat_template_kwargs": {"enable_thinking": False},
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {"name": "eua_full_scene", "schema": EUA_FULL_SCHEMA},
                },
            },
        )
        if not res.ok:
            raise RuntimeError(f"vLLM error {res.status_code}: {res.text[:400]}")
        content = res.json()["choices"][0]["message"]["content"]
        design = json.loads(content)
        messages.append({"role": "assistant", "content": content})

        attempt_dir = Path(work_dir) / f"attempt_{attempt}"
        editor = StatefulSceneEditor(libero_assets_root, attempt_dir, seed=seed)
        editor.dr_level = dr_level
        try:
            for item in design.get("procedural_assets", []):
                editor.add_procedural_object(item)
            for fix in design.get("fixtures", []):
                editor.add_fixture(fix)
            editor.target_id = design["target_id"]
            editor.destination_id = design["destination_id"]
            editor.relation = design["relation"]
            editor.extra_props = list(design.get("extra_libero_props") or [])
            contract, preview_path = editor.compile_and_validate(
                scene_id=scene_id,
                targeted_hypothesis=prompt[:240],
                collection_mode=collection_mode,
                rationale=design.get("rationale", ""),
            )
            history.append({"attempt": attempt, "status": "PASS", "design": design})
            return {
                "contract": contract,
                "preview_path": str(preview_path),
                "design": design,
                "attempts": attempt + 1,
                "critic_history": history,
            }
        except Exception as exc:
            err_msg = str(exc)
            history.append({"attempt": attempt, "status": "CRITIC_REJECT", "error": err_msg})
            if attempt >= max_repairs:
                raise RuntimeError(f"EUA failed Physics Critic after {max_repairs + 1} attempts: {err_msg}") from exc
            messages.append({
                "role": "user",
                "content": (
                    f"PHYSICS CRITIC REJECTED YOUR SCENE: {err_msg}. "
                    "Fix the fixture coordinates, object dimensions, or destination compatibility and return repaired JSON."
                ),
            })
    raise RuntimeError("Unreachable")


def create_counterfactual_forks(
    failed_scene_spec_path: str | Path,
    out_dir: str | Path,
) -> list[dict[str, Any]]:
    """Physical Counterfactual Forker: given a failed scene e*, generate controlled
    single-factor intervention forks do(factor_i = nominal) while holding ALL other variables constant."""
    src_path = Path(failed_scene_spec_path).resolve()
    base_spec = json.loads(src_path.read_text(encoding="utf-8"))
    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    forks: list[dict[str, Any]] = []

    def _emit(factor: str, desc: str, spec: dict[str, Any]) -> None:
        p = out / f"fork_do_{factor}.json"
        spec["scene_name"] = f"{base_spec.get('scene_name', 'scene')}_do_{factor}"
        p.write_text(json.dumps(spec, indent=2), encoding="utf-8")
        forks.append({"factor": factor, "intervention": desc, "scene_spec_path": str(p)})

    # Fork 1: do(table_height = 0.80m nominal)
    cur_z = float((base_spec.get("table") or {}).get("offset", [0, 0, 0.80])[2])
    if abs(cur_z - 0.80) > 0.005:
        s1 = copy.deepcopy(base_spec)
        s1.setdefault("table", {})["offset"] = [0.0, 0.0, 0.80]
        _emit("table_height", f"table_z {cur_z:.3f}m -> 0.800m", s1)

    # Fork 2: do(physics_dr = nominal friction 1.0, mass 1.0, delay 0)
    pdr = base_spec.get("physics_dr") or {}
    if abs(float(pdr.get("geom_friction_scale", 1.0)) - 1.0) > 0.05 or abs(float(pdr.get("body_mass_scale", 1.0)) - 1.0) > 0.05:
        s2 = copy.deepcopy(base_spec)
        s2["physics_dr"] = {"geom_friction_scale": 1.0, "body_mass_scale": 1.0, "action_delay_ticks": 0}
        _emit("physics_dynamics", f"friction/mass {pdr} -> nominal 1.0", s2)

    # Fork 3: do(appearance = nominal light-wood + light-gray-plaster + brightness 1.0)
    s3 = copy.deepcopy(base_spec)
    s3.setdefault("table", {})["texture_path"] = str((ROBOSUITE_TEXTURES / "light-wood.png").resolve())
    s3["appearance"] = {
        "wall": str((ROBOSUITE_TEXTURES / "light-gray-plaster.png").resolve()),
        "camera_delta": [0.0, 0.0, 0.0],
        "camera_euler_deg": [0.0, 0.0, 0.0],
        "brightness": 1.0,
        "rgb_tint": [1.0, 1.0, 1.0],
        "ambient_scale": 1.0,
        "light_pos_delta": [0.0, 0.0, 0.0],
    }
    _emit("visual_appearance", "table/wall/lighting/camera -> nominal", s3)

    # Fork 4: do(clutter = 0) 鈥?keep ONLY target & destination manipulands
    goal = base_spec["goal"]
    keep_ids = {goal["target_id"], goal["destination_id"]}
    if len(base_spec.get("objects", [])) > len(keep_ids):
        s4 = copy.deepcopy(base_spec)
        s4["objects"] = [o for o in base_spec["objects"] if o["id"] in keep_ids]
        _emit("clutter", f"remove {len(base_spec['objects']) - len(keep_ids)} distractor objects", s4)

    # Fork 5: do(fixtures = []) 鈥?remove 3D fixtures (shelf/partition/cabinet) to isolate geometric occlusion/obstacle effect
    if base_spec.get("fixtures"):
        s5 = copy.deepcopy(base_spec)
        s5["fixtures"] = []
        _emit("fixtures_3d", f"remove {len(base_spec['fixtures'])} 3D fixtures", s5)

    return forks


BLENDER_RECIPE_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["name", "visual_name", "material", "color_rgb", "profile_rz_mm", "rationale"],
    "properties": {
        "rationale": {"type": "string"},
        "name": {"type": "string"},
        "visual_name": {"type": "string"},
        "material": {"type": "string", "enum": ["ceramic", "wood", "metal", "plastic", "glass"]},
        "color_rgb": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
        "segments": {"type": "integer"},
        "profile_rz_mm": {
            "type": "array",
            "minItems": 5,
            "maxItems": 14,
            "items": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2},
        },
        "handle": {
            "type": ["object", "null"],
            "additionalProperties": False,
            "required": ["depth_mm", "thickness_mm", "z_low_ratio", "z_high_ratio", "mirror_dual"],
            "properties": {
                "depth_mm": {"type": "number"},
                "thickness_mm": {"type": "number"},
                "z_low_ratio": {"type": "number"},
                "z_high_ratio": {"type": "number"},
                "mirror_dual": {"type": "boolean"},
            },
        },
        "spout": {
            "type": ["object", "null"],
            "additionalProperties": False,
            "required": ["z_ratio", "length_mm", "radius_mm", "angle_deg"],
            "properties": {
                "z_ratio": {"type": "number"},
                "length_mm": {"type": "number"},
                "radius_mm": {"type": "number"},
                "angle_deg": {"type": "number"},
            },
        },
        "lid": {
            "type": ["object", "null"],
            "additionalProperties": False,
            "required": ["radius_mm", "thickness_mm", "knob_radius_mm", "knob_height_mm"],
            "properties": {
                "radius_mm": {"type": "number"},
                "thickness_mm": {"type": "number"},
                "knob_radius_mm": {"type": "number"},
                "knob_height_mm": {"type": "number"},
            },
        },
    },
}


def propose_blender_asset(
    prompt: str,
    *,
    seed: int = 1,
    vllm_url: str = DEFAULT_VLLM_URL,
    model: str = DEFAULT_MODEL,
) -> dict[str, Any]:
    """Ask local Thor Qwen 27B to design a custom 3D object recipe (revolved profile + handle + spout + lid)
    for Blender 4.2 Headless execution on the x86-64 RTX 4090 node."""
    sys_msg = (
        "You are an Environment-Use Agent (EUA) 3D industrial designer creating physically valid tabletop kitchen objects "
        "for Blender 4.2 revolved-mesh modeling and Franka Panda manipulation. "
        "Design `profile_rz_mm`: a closed hollow cross-section list of [radius_mm, z_mm] pairs starting at bottom center [0, 0], "
        "going out along the flat base (e.g. [38, 0]), up the outer wall (radius 30..58mm, height 55..110mm), over the rim, "
        "down the inner wall (5-6mm thinner), and back to inner bottom center [0, 7]. "
        "Include `handle` (mirror_dual=true for two-handled pots, false for single-handle teapots/mugs), "
        "optional `spout` (for teapots/kettles), and optional `lid` (radius_mm matching top rim radius, knob_radius_mm 8..14). "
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
                "json_schema": {"name": "blender_asset_recipe", "schema": BLENDER_RECIPE_SCHEMA},
            },
        },
    )
    if not res.ok:
        raise RuntimeError(f"vLLM error {res.status_code}: {res.text[:400]}")
    recipe = json.loads(res.json()["choices"][0]["message"]["content"])
    recipe["name"] = "".join(c if (c.isalnum() or c == "_") else "_" for c in recipe["name"].strip()) or "qwen_asset"
    recipe.setdefault("segments", 32)
    return recipe
