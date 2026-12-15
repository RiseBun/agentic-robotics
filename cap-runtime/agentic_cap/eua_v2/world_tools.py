"""EUA 2.0 Atomic World-Building, Observation, Measurement & Verification Toolbox.

Gives Qwen 27B VLM the exact same closed-loop Agent-Tool-Feedback capabilities that RUA has:
  - Active Visual & Geometric Observation: observe_world (real MuJoCo multi-view RGB -> VLM),
    inspect_scene_graph, measure_distance
  - Incremental World Editing: add_fixture, add_asset, move_object, remove_object, define_task
  - Live Physics & Operability Verification: verify_physics (settle + 6-pillar probes),
    check_reachability (real Franka Panda 6-DoF IK in mm)
  - Recovery & Memory: checkpoint, rollback, search_skill_memory, save_skill_memory
"""
from __future__ import annotations

import re
import tempfile
from functools import wraps
from inspect import signature
import base64
import copy
import io
import json
import math
import urllib.request
from dataclasses import asdict
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
from PIL import Image, ImageDraw

from ..scene_factory.hybrid_catalog import HybridAssetEngine
from ..scene_factory.asset_validator import validate_asset_spec
from ..scene_factory.mimic_generator import _top_down_rot, solve_panda_ik
from ..scene_factory.physics_gate import settle
from ..scene_factory.procedural_assets import (
    create_bowl,
    create_box,
    create_cylinder_can,
    create_drawer_cabinet,
    create_mug,
    create_partition_wall,
    create_shelf,
    create_tray,
)
from ..scene_factory.world_spec import PlacementNode, SupportSurface, TaskSpec, WorldSpec
from ..video2sim_env import make_video2sim_adapter
from .skill_memory import SkillMemoryBank
from .spatial_solver import SpatialConstraint, solve_spatial_constraints

REPO = Path(__file__).resolve().parents[3]
DEFAULT_ASSETS_ROOT = REPO / "third_party/libero-pro/libero/libero/assets"

EUA_TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "search_skill_memory",
            "description": "Search persistent skill memory for verified past environment designs, workspace envelopes, and repair lessons.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_available_assets",
            "description": "List available catalog assets (graspables, supports, containers), procedural generators, and 3D fixtures.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "add_fixture",
            "description": "Add a 3D fixture (shelf, drawer_cabinet, partition_wall) onto the tabletop and auto-register its hierarchical SupportSurfaces (level_1, level_2, drawer_interior, cabinet_top).",
            "parameters": {
                "type": "object",
                "properties": {
                    "fixture_type": {"type": "string", "description": "Procedural (shelf, drawer_cabinet, partition_wall) OR any real catalog appliance/fixture (microwave, short_fridge, flat_stove, wooden_cabinet, white_cabinet, desk_caddy, wine_rack, wooden_two_layer_shelf, bowl_drainer, etc.)"},
                    "fixture_id": {"type": "string"},
                    "x": {"type": "number", "description": "World X in meters (table range [-0.28, 0.28])"},
                    "y": {"type": "number", "description": "World Y in meters (table range [-0.30, 0.30])"},
                    "yaw_deg": {"type": "number", "default": 0.0},
                    "width": {"type": "number"},
                    "depth": {"type": "number"},
                    "height": {"type": "number"},
                },
                "required": ["fixture_type", "fixture_id", "x", "y"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "add_asset",
            "description": "Add a catalog asset (alphabet_soup, plate, basket, butter, akita_black_bowl, porcelain_mug, tomato_sauce, ketchup, cream_cheese, milk) OR procedural asset (procedural_mug, procedural_bowl, procedural_can, procedural_box, procedural_tray) onto any SupportSurface.",
            "parameters": {
                "type": "object",
                "properties": {
                    "asset_type": {"type": "string"},
                    "object_id": {"type": "string"},
                    "parent_id": {"type": "string", "default": "table"},
                    "surface_name": {"type": "string", "default": "table_top"},
                    "local_x": {"type": "number", "default": 0.0},
                    "local_y": {"type": "number", "default": 0.0},
                    "yaw_deg": {"type": "number", "default": 0.0},
                    "diameter_mm": {"type": "number"},
                    "height_mm": {"type": "number"},
                    "color_rgb": {"type": "array", "items": {"type": "number"}},
                    "material": {"type": "string", "default": "ceramic"},
                },
                "required": ["asset_type", "object_id", "parent_id", "surface_name", "local_x", "local_y"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "move_object",
            "description": "Incrementally reposition an existing object (or fixture) to a new surface/coordinates without rebuilding the scene.",
            "parameters": {
                "type": "object",
                "properties": {
                    "object_id": {"type": "string"},
                    "parent_id": {"type": "string"},
                    "surface_name": {"type": "string"},
                    "local_x": {"type": "number"},
                    "local_y": {"type": "number"},
                    "yaw_deg": {"type": "number"},
                },
                "required": ["object_id", "local_x", "local_y"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "remove_object",
            "description": "Remove an existing object or fixture from the world.",
            "parameters": {
                "type": "object",
                "properties": {"object_id": {"type": "string"}},
                "required": ["object_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "define_task",
            "description": "Bind the manipulation task goal (target_id, relation, destination_id, language) to the current world.",
            "parameters": {
                "type": "object",
                "properties": {
                    "target_id": {"type": "string"},
                    "relation": {"type": "string", "enum": ["on", "inside", "inside_drawer", "on_shelf"]},
                    "destination_id": {"type": "string"},
                    "language": {"type": "string"},
                },
                "required": ["target_id", "relation", "destination_id", "language"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "inspect_scene_graph",
            "description": "Inspect the current hierarchical WorldSpec: all fixtures, support surfaces, objects, resolved 3D world coordinates, and task definition.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "measure_distance",
            "description": "Measure exact 3D center distance (mm), XY distance (mm), Z delta (mm), and horizontal surface clearance (mm) between two objects or fixtures.",
            "parameters": {
                "type": "object",
                "properties": {
                    "id_a": {"type": "string"},
                    "id_b": {"type": "string"},
                },
                "required": ["id_a", "id_b"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "observe_world",
            "description": "Render real multi-view MuJoCo RGB images (front-iso agentview + overhead wrist view) of the current 3D world so you can visually inspect layout, alignment, and clearance.",
            "parameters": {
                "type": "object",
                "properties": {"note": {"type": "string"}},
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "verify_physics",
            "description": "Compile the current world in MuJoCo, run physical settling, check stability/penetration/hierarchical support, and run 6-pillar functional asset probes (cavity + handle/knob).",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_reachability",
            "description": "Run real Franka Panda 6-DoF Jacobian IK at the object's 3D grasp pose and 8cm pre-grasp approach pose, returning exact IK position error in mm.",
            "parameters": {
                "type": "object",
                "properties": {"object_id": {"type": "string"}},
                "required": ["object_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "checkpoint",
            "description": "Save a named snapshot of the current WorldSpec before trying a risky edit.",
            "parameters": {
                "type": "object",
                "properties": {"label": {"type": "string"}},
                "required": ["label"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "rollback",
            "description": "Rollback the WorldSpec to a previously saved checkpoint label.",
            "parameters": {
                "type": "object",
                "properties": {"label": {"type": "string"}},
                "required": ["label"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "compose_blender_asset",
            "description": "Compose a custom 3D vessel (pot, teapot, cup, vase) via remote Matpool Blender (bpy) (revolved profile + optional handle/spout/lid), automatically compiled with segmented hollow convex collision walls, handle/knob collisions, and 6-pillar functional MuJoCo probes, then placed on a SupportSurface.",
            "parameters": {
                "type": "object",
                "properties": {
                    "object_id": {"type": "string"},
                    "visual_name": {"type": "string"},
                    "profile_rz_mm": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}},
                    "color_rgb": {"type": "array", "items": {"type": "number"}},
                    "material": {"type": "string", "default": "ceramic"},
                    "handle": {"type": "object"},
                    "spout": {"type": "object"},
                    "lid": {"type": "object"},
                    "parent_id": {"type": "string", "default": "table"},
                    "surface_name": {"type": "string", "default": "table_top"},
                    "local_x": {"type": "number", "default": 0.0},
                    "local_y": {"type": "number", "default": 0.0},
                },
                "required": ["object_id", "visual_name", "profile_rz_mm", "local_x", "local_y"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_assets",
            "description": "Search the 81+ unified digital asset registry (graspables, supports, containers, articulated appliances & furniture, procedural) by keyword or role.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Keyword(s) e.g. 'microwave stove frypan', 'book desk mug', 'wine bottle'"},
                    "role": {"type": "string", "description": "Optional filter: graspable | support | container | fixture"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "set_relation",
            "description": "Declare a semantic spatial constraint between objects/fixtures (solved jointly by solve_layout): left_of, right_of, in_front_of, behind, between, clearance_from, reachable_by.",
            "parameters": {
                "type": "object",
                "properties": {
                    "object_id": {"type": "string"},
                    "relation": {"type": "string", "enum": ["left_of", "right_of", "in_front_of", "behind", "between", "clearance_from", "reachable_by"]},
                    "anchor_id": {"type": "string", "description": "Reference object/fixture ID, or 'panda' for reachable_by"},
                    "distance_m": {"type": "number"},
                    "min_clearance_m": {"type": "number", "default": 0.045},
                    "anchor_b_id": {"type": "string", "description": "Second anchor for 'between' relation"},
                },
                "required": ["object_id", "relation", "anchor_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "solve_layout",
            "description": "Run the deterministic multi-constraint spatial solver to compute exact collision-free, reachable XY coordinates satisfying all declared set_relation constraints.",
            "parameters": {
                "type": "object",
                "properties": {
                    "global_min_clearance_m": {"type": "number", "default": 0.035},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_robocasa_kitchens",
            "description": "Search the full multi-zone RoboCasa 1.0.1 kitchen simulator (374 tasks, 66 layouts x 61 styles, 27 interactive appliance/fixture types, 198 Lightwheel/Objaverse object categories).",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Keyword filter e.g. 'microwave', 'cabinet', 'coffee', 'fridge', 'stove'"},
                    "limit": {"type": "integer", "default": 20},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "build_robocasa_kitchen_env",
            "description": "Instantiate, settle, and multi-view render a full multi-zone RoboCasa 1.0.1 kitchen environment with a mobile Franka PandaOmron robot (use layout_id=-1, style_id=-1 to auto-select a compatible layout/style).",
            "parameters": {
                "type": "object",
                "properties": {
                    "task": {"type": "string", "description": "Registered RoboCasa task name e.g. 'OpenCabinet', 'PickPlaceCounterToCabinet', 'OpenMicrowave', 'PrepareCoffee'"},
                    "layout_id": {"type": "integer", "default": -1},
                    "style_id": {"type": "integer", "default": -1},
                    "seed": {"type": "integer", "default": 42},
                    "robot": {"type": "string", "default": "PandaOmron"},
                    "obj_registries": {"type": "string", "default": "lightwheel"},
                },
                "required": ["task"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "rc_create_world",
            "description": "Create a PERSISTENT live RoboCasa full kitchen on the World Server so you can continuously move objects, open/close doors, snapshot, rollback, verify (G1-G6), and collect data from THIS EXACT world.",
            "parameters": {
                "type": "object",
                "properties": {
                    "task": {"type": "string", "default": "PickPlaceCounterToSink"},
                    "layout_id": {"type": "integer", "default": -1},
                    "style_id": {"type": "integer", "default": -1},
                    "seed": {"type": "integer", "default": 42},
                    "robot": {"type": "string", "default": "PandaOmron"},
                    "obj_registries": {"type": "string", "default": "objaverse,lightwheel"},
                },
                "required": ["task"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "rc_get_world_graph",
            "description": "Read the live unified WorldSpec 3.0 scene graph (all fixtures with door/drawer open fractions, all movable objects with 3D positions, robot pose, snapshots).",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "rc_move_object",
            "description": "Move a movable object inside the live RoboCasa kitchen by relative offset (dx,dy,dz), absolute (x,y,z), or semantic relation (left_of/right_of/front_of/behind anchor_id) and settle physics.",
            "parameters": {
                "type": "object",
                "properties": {
                    "object_id": {"type": "string"},
                    "dx": {"type": "number", "default": 0.0},
                    "dy": {"type": "number", "default": 0.0},
                    "dz": {"type": "number", "default": 0.0},
                    "x": {"type": "number"},
                    "y": {"type": "number"},
                    "z": {"type": "number"},
                    "relation": {"type": "string", "enum": ["left_of", "right_of", "front_of", "behind"]},
                    "anchor_id": {"type": "string"},
                    "distance_m": {"type": "number", "default": 0.12},
                },
                "required": ["object_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "rc_set_fixture_state",
            "description": "Open or close a door/drawer/microwave/fridge fixture in the live kitchen to an exact fraction in [0.0, 1.0].",
            "parameters": {
                "type": "object",
                "properties": {
                    "fixture_id": {"type": "string"},
                    "open_fraction": {"type": "number", "default": 0.75},
                },
                "required": ["fixture_id", "open_fraction"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "rc_snapshot",
            "description": "Save an exact MuJoCo state snapshot of the live kitchen for rollback or counterfactual diffing.",
            "parameters": {"type": "object", "properties": {"label": {"type": "string"}}, "required": ["label"]},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "rc_restore",
            "description": "Restore the live kitchen to a previously saved snapshot label.",
            "parameters": {"type": "object", "properties": {"label": {"type": "string"}}, "required": ["label"]},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "rc_diff_world",
            "description": "Compute exact numerical diff (moved objects in mm + changed fixture door fractions) between two snapshots (or snapshot vs current).",
            "parameters": {
                "type": "object",
                "properties": {"label_a": {"type": "string"}, "label_b": {"type": "string"}},
                "required": ["label_a"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "rc_verify_6layer",
            "description": "Run independent 6-layer verification (G1 semantic, G2 spatial, G3 physics stability, G4 functional articulation, G5 robot reachability, optional G6 execution check) on the live kitchen.",
            "parameters": {
                "type": "object",
                "properties": {
                    "required_objects": {"type": "array", "items": {"type": "string"}},
                    "required_fixtures": {"type": "array", "items": {"type": "string"}},
                    "run_execution_check": {"type": "boolean", "default": False},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "rc_collect_data",
            "description": "Collect a verified mobile-arm LeRobot v2.1 trajectory directly on THIS EXACT edited live kitchen (saves world_spec_v3.json alongside the dataset).",
            "parameters": {
                "type": "object",
                "properties": {"out_subdir": {"type": "string", "default": "exact_world_dataset"}},
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "save_skill_memory",
            "description": "Save the verified world design and lessons learned into persistent SkillMemoryBank (call ONLY after verify_physics passes).",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "description": {"type": "string"},
                    "tags": {"type": "array", "items": {"type": "string"}},
                    "lessons": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["name", "description", "lessons"],
            },
        },
    },
]


DIRECTIONS = {"left_of": (-1, 0), "right_of": (1, 0), "front_of": (0, -1), "behind": (0, 1)}
EUA_TOOL_SCHEMAS.append({
    "type": "function",
    "function": {
        "name": "place_relative",
        "description": "Move an object on the same surface once, relative to an anchor. World +X right, +Y behind. Distance in metres between centers. Reject conflicts without changing the scene.",
        "parameters": {"type": "object", "properties": {
            "object_id": {"type": "string"}, "anchor_id": {"type": "string"},
            "relation": {"type": "string", "enum": list(DIRECTIONS)},
            "distance_m": {"type": "number", "exclusiveMinimum": 0},
            "clearance_m": {"type": "number", "minimum": 0}},
            "required": ["object_id", "anchor_id", "relation", "distance_m"]},
    },
})


EUA_TOOL_SCHEMAS.append({
    "type": "function",
    "function": {
        "name": "repair_placement",
        "description": "Resolve overlap for one tabletop object. Searches a central 1 cm grid using footprint clearance. Recheck physics and both IK endpoints afterwards.",
        "parameters": {"type": "object", "properties": {
            "object_id": {"type": "string"},
            "clearance_m": {"type": "number", "minimum": 0, "maximum": 0.2}},
            "required": ["object_id"]},
    },
})


def scene_edit(fn):
    """Commit only successful edits. Generated files remain immutable across checkpoints."""
    @wraps(fn)
    def edit(self, *args, **kwargs):
        params = signature(fn).bind(self, *args, **kwargs).arguments
        snapshot = copy.deepcopy((self.world, self.asset_specs))
        base = self.assets_dir
        committed = False
        try:
            if fn.__name__ in ("tool_add_asset", "tool_add_fixture", "tool_compose_blender_asset"):
                fixture = "fixture_id" in params
                key = params["fixture_id" if fixture else "object_id"]
                if not re.fullmatch(r"[A-Za-z0-9_-]+", key) or key == "table":
                    raise ValueError("Invalid or reserved asset ID")
                if any(o["id"] == key for o in (self.world.objects if fixture else self.world.fixtures)):
                    raise ValueError("ID already used by another entity type")
                if not fixture and any(p.parent_id == key for p in self.world.placements):
                    raise ValueError("Move dependent objects before replacing their parent")
                self.asset_specs.pop(key, None)
                if params.get("asset_type") not in self.catalog:
                    self.assets_dir = Path(tempfile.mkdtemp(dir=base, prefix="edit_"))
            result = fn(self, *args, **kwargs)
            if result.get("ok"):
                self.world.to_scene_factory_spec()
                self.revision += 1
                self.last_physics_ok = False
                self.last_reachability.clear()
                committed = True
                self._push_live_viser()
            return result
        finally:
            self.assets_dir = base
            if not committed:
                self.world, self.asset_specs = snapshot
    return edit


class EUAWorldToolbox:
    """Stateful incremental world-editing & verification environment for EUA 2.0."""

    def __init__(
        self,
        work_dir: str | Path,
        *,
        world_id: str = "eua_v2_world",
        seed: int = 1,
        memory_path: str | Path = REPO / "research/eua_v2_skill_memory.json",
        assets_root: str | Path = DEFAULT_ASSETS_ROOT,
        live_viser_sync_url: str | None = "http://127.0.0.1:8090/api/sync_spec",
    ):
        self.work_dir = Path(work_dir).resolve()
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.assets_dir = self.work_dir / "proc_assets"
        self.assets_dir.mkdir(exist_ok=True)
        self.engine = HybridAssetEngine(assets_root, self.assets_dir)
        kitchen = REPO / "third_party/nvidia-kitchen"
        self.catalog_errors = {}
        for path in sorted(kitchen.glob("*/*/model.xml")):
            try:
                self.engine.load_nvidia_kitchen_prop(kitchen, path.parent.name)
            except (ValueError, OSError) as exc:
                self.catalog_errors[path.parent.name] = str(exc)
        self.catalog = self.engine.catalog
        self.revision = 0
        self.memory = SkillMemoryBank(memory_path)
        self.live_viser_sync_url = live_viser_sync_url

        self.world = WorldSpec(world_id=world_id, seed=seed)
        self.asset_specs: dict[str, Any] = {}
        self.checkpoints: dict[str, tuple[WorldSpec, dict]] = {}
        self.step_count = 0
        self.last_physics_ok = False
        self.last_reachability: dict[str, dict[str, Any]] = {}
        self.rendered_images: list[str] = []
        self.spatial_constraints: list[SpatialConstraint] = []

    def acceptance(self):
        rc_wid = getattr(self, "active_robocasa_world_id", None)
        if rc_wid and not self.world.objects and not self.world.fixtures:
            v = getattr(self, "last_robocasa_verification", None) or {}
            checks = ["semantic_valid", "spatial_valid", "physics_valid", "functional_valid", "reachable"]
            missing = [k for k in checks if not v.get(k)]
            return {
                "ok": len(missing) == 0 and bool(v.get("ok")),
                "mode": "robocasa_persistent_world_v3",
                "world_id": rc_wid,
                "revision": v.get("revision", self.revision),
                "semantic_valid": bool(v.get("semantic_valid")),
                "spatial_valid": bool(v.get("spatial_valid")),
                "physics_valid": bool(v.get("physics_valid")),
                "functional_valid": bool(v.get("functional_valid")),
                "reachable": bool(v.get("reachable")),
                "execution_success": bool(v.get("execution_success")),
                "dataset_accepted": bool(v.get("dataset_accepted")),
                "missing": missing,
            }
        rc = getattr(self, "last_robocasa_env", None)
        if rc and rc.get("ok") and not self.world.objects and not self.world.fixtures:
            return {
                "ok": False,
                "mode": "robocasa_unverified",
                "missing": ["verify_6layer"],
            }
        task = self.world.task
        missing = []
        if not self.last_physics_ok:
            missing.append("verify_physics")
        if not task:
            missing.append("define_task")
        else:
            for key in (task.target_id, task.destination_id):
                if not self.last_reachability.get(key, {}).get("reachable"):
                    missing.append(f"check_reachability:{key}")
        return {"ok": not missing, "revision": self.revision, "missing": missing}

    def tool_place_relative(self, object_id: str, anchor_id: str, relation: str,
                            distance_m: float, clearance_m: float = 0.0):
        nodes = {p.object_id: p for p in self.world.placements}
        if object_id == anchor_id or relation not in DIRECTIONS:
            raise ValueError("Choose different objects and a supported direction")
        if not (0 < distance_m < math.inf and 0 <= clearance_m < math.inf):
            raise ValueError("Invalid distance or clearance")
        node, anchor = nodes[object_id], nodes[anchor_id]
        surface = (node.parent_id, node.surface_name)
        if surface != (anchor.parent_id, anchor.surface_name):
            raise ValueError("Objects must share one support surface")
        _, yaw = self.world.resolve_world_pose(node)
        angle = yaw - node.yaw_rad
        dx, dy = DIRECTIONS[relation]
        c, s = math.cos(angle), math.sin(angle)
        x = anchor.local_xy[0] + distance_m * (c*dx + s*dy)
        y = anchor.local_xy[1] + distance_m * (c*dy - s*dx)
        conflict = self._placement_conflict(node, x, y, clearance_m)
        return conflict or self.tool_move_object(object_id, x, y)

    def tool_repair_placement(self, object_id: str, clearance_m: float = 0.005):
        """Nearest feasible tabletop grid point within the central Panda workspace."""
        node = next((p for p in self.world.placements if p.object_id == object_id), None)
        if not node or node.parent_id != "table" or not 0 <= clearance_m <= 0.20:
            raise ValueError("Need a tabletop object and clearance between 0 and 0.20 m")
        grid = [(i / 100, j / 100) for i in range(-12, 13) for j in range(-18, 19)]
        for x, y in sorted(grid, key=lambda xy: math.dist(xy, node.local_xy)):
            if not self._placement_conflict(node, x, y, clearance_m):
                return self.tool_move_object(object_id, x, y)
        return {"ok": False, "error": "No candidate in central workspace. Move blockers."}

    def _placement_conflict(self, node, x, y, clearance_m):
        object_id = node.object_id
        surface = (node.parent_id, node.surface_name)
        nodes = {p.object_id: p for p in self.world.placements}
        radius = {o["id"]: float(o["radius"]) for o in self.world.objects}
        r = radius[object_id]
        if node.surface_name == "rim":
            return {"ok": False, "error": "Move the lid onto a planar surface first"}
        if node.parent_id == "table":
            w, h = self.world.room["table_full_size"][:2]
            lo, hi = [-w/2, -h/2], [w/2, h/2]
        else:
            lo, hi = next(t.bounds_xy for t in self.world.surfaces if (t.parent_id, t.name) == surface)
        if any(v-r < lo[i] or v+r > hi[i] for i, v in enumerate((x, y))):
            return {"ok": False, "error": "Outside support bounds"}
        for key, other in nodes.items():
            if key == object_id or surface != (other.parent_id, other.surface_name):
                continue
            required = r + radius[key] + clearance_m
            if math.dist([x, y], other.local_xy) + 1e-8 < required:
                return {"ok": False, "conflict": key, "min_center_distance_m": round(required, 6)}
        if node.parent_id == "table":
            for f in self.world.fixtures:
                fx, fy = f["world_xy"]
                theta = f.get("yaw_rad", 0)
                u, v = math.cos(theta), math.sin(theta)
                local = [(x-fx)*u + (y-fy)*v, (y-fy)*u - (x-fx)*v]
                lo, hi = f["bounds"]
                if math.dist(local, [min(max(t, lo[i]), hi[i]) for i,t in enumerate(local)]) < r + clearance_m:
                    return {"ok": False, "conflict": f["id"], "error": "Fixture footprint"}
        return None

    def _compile_spec_file(self, tag: str = "live") -> Path:
        rc_wid = getattr(self, "active_robocasa_world_id", None)
        if rc_wid and not self.world.objects and not self.world.fixtures:
            from agentic_cap.eua_v2.robocasa_bridge import rc_get_world_graph
            g = rc_get_world_graph(rc_wid)
            out_path = self.work_dir / f"{self.world.world_id}_{tag}_spec.json"
            payload = g.get("world_graph") if g.get("ok") else {"schema": "world_spec.v3", "world_id": rc_wid, "error": g.get("error")}
            out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            return out_path
        spec = self.world.to_scene_factory_spec()
        if not spec.get("goal") and tag != "final" and len(spec.get("objects", [])) >= 2:
            spec["goal"] = {
                "relation": "on",
                "target_id": spec["objects"][0]["id"],
                "destination_id": spec["objects"][1]["id"],
            }
        elif not spec.get("goal") and tag != "final" and len(spec.get("objects", [])) == 1:
            spec["goal"] = {
                "relation": "on",
                "target_id": spec["objects"][0]["id"],
                "destination_id": spec["objects"][0]["id"],
            }
        sp = self.work_dir / f"{self.world.world_id}_{tag}_spec.json"
        sp.write_text(json.dumps(spec, indent=2, ensure_ascii=False), encoding="utf-8")
        return sp

    def _push_live_viser(self) -> None:
        if not self.live_viser_sync_url:
            return
        if not self.world.objects and not self.world.fixtures:
            return
        try:
            sp = self._compile_spec_file("live")
            payload = json.dumps({"spec_path": str(sp), "seed": int(self.world.seed)}).encode("utf-8")
            req = urllib.request.Request(
                self.live_viser_sync_url,
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=8) as _:
                pass
        except Exception:
            pass

    def execute_tool(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        self.step_count += 1
        fn = getattr(self, f"tool_{name}", None)
        if fn is None:
            return {"ok": False, "error": f"Unknown tool: {name}"}
        try:
            return fn(**(args or {}))
        except Exception as exc:
            return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

    def tool_search_skill_memory(self, query: str) -> dict[str, Any]:
        hits = self.memory.search(query, top_k=3)
        return {"ok": True, "count": len(hits), "skills": hits}

    def tool_list_available_assets(self) -> dict[str, Any]:
        by_role: dict[str, list[str]] = {"graspable": [], "support": [], "container": []}
        for k, v in self.catalog.items():
            by_role.setdefault(v.get("role", "graspable"), []).append(k)
        return {
            "ok": True,
            "catalog": by_role,
            "unavailable": self.catalog_errors,
            "procedural": ["procedural_mug", "procedural_bowl", "procedural_can", "procedural_box", "procedural_tray"],
            "fixtures": ["shelf", "drawer_cabinet", "partition_wall"],
        }

    @scene_edit
    def tool_add_fixture(
        self,
        fixture_type: str,
        fixture_id: str,
        x: float,
        y: float,
        yaw_deg: float = 0.0,
        width: float | None = None,
        depth: float | None = None,
        height: float | None = None,
    ) -> dict[str, Any]:
        self.world.fixtures = [f for f in self.world.fixtures if f["id"] != fixture_id]
        self.world.surfaces = [s for s in self.world.surfaces if s.parent_id != fixture_id]

        if fixture_type == "shelf":
            spec = create_shelf(
                self.assets_dir,
                name=fixture_id,
                width=float(width or 0.24),
                depth=float(depth or 0.14),
                tier_height=float(height or 0.115),
            )
            zs = spec.geometry.get("support_surface_z", [0.115, 0.230])
            w, d = float(width or 0.24), float(depth or 0.14)
            surfs = [
                SupportSurface("level_1", fixture_id, float(zs[0]), [[-w * 0.42, -d * 0.38], [w * 0.42, d * 0.38]]),
                SupportSurface("level_2", fixture_id, float(zs[-1]), [[-w * 0.42, -d * 0.38], [w * 0.42, d * 0.38]]),
            ]
        elif fixture_type == "drawer_cabinet":
            spec = create_drawer_cabinet(
                self.assets_dir,
                name=fixture_id,
                width=float(width or 0.22),
                depth=float(depth or 0.18),
                height=float(height or 0.14),
            )
            w, d = float(width or 0.22), float(depth or 0.18)
            dz = float(spec.geometry.get("drawer_floor_z", 0.025))
            tz = float(spec.geometry.get("top_surface_z", float(height or 0.14)))
            surfs = [
                SupportSurface("drawer_interior", fixture_id, dz, [[-w * 0.35, -d * 0.35], [w * 0.35, d * 0.35]], articulation_joint="drawer_slide", surface_type="drawer"),
                SupportSurface("cabinet_top", fixture_id, tz, [[-w * 0.42, -d * 0.42], [w * 0.42, d * 0.42]]),
            ]
        elif fixture_type == "partition_wall":
            spec = create_partition_wall(
                self.assets_dir,
                name=fixture_id,
                width=float(width or 0.22),
                height=float(height or 0.11),
            )
            surfs = []
        elif fixture_type in self.catalog:
            entry = dict(self.catalog[fixture_type])
            lo, hi = entry["bounds"]
            entry["id"] = fixture_id
            entry["world_xy"] = [round(float(x), 4), round(float(y), 4)]
            entry["yaw_rad"] = round(math.radians(float(yaw_deg)), 5)
            entry["spawn_z_offset"] = round(0.001 - float(lo[2]), 5)
            entry["role"] = "fixture"
            top_z = round(float(hi[2] - lo[2]), 4)
            w_f = float(hi[0] - lo[0])
            d_f = float(hi[1] - lo[1])
            surfs = [SupportSurface("top_surface", fixture_id, top_z, [[-w_f * 0.4, -d_f * 0.4], [w_f * 0.4, d_f * 0.4]])]
            self.world.fixtures.append(entry)
            self.world.surfaces.extend(surfs)
            return {
                "ok": True,
                "fixture_id": fixture_id,
                "fixture_type": fixture_type,
                "source": "catalog_articulated",
                "world_xy": entry["world_xy"],
                "registered_surfaces": [s.name for s in surfs],
            }
        else:
            return {"ok": False, "error": f"Unsupported fixture_type: {fixture_type}. Call search_assets(query, role='fixture')."}

        self.asset_specs[fixture_id] = spec
        fdict = spec.to_catalog_entry()
        fdict["id"] = fixture_id
        fdict["world_xy"] = [round(float(x), 4), round(float(y), 4)]
        fdict["yaw_rad"] = round(math.radians(float(yaw_deg)), 5)
        fdict["spawn_z_offset"] = round(0.001 - float(spec.bounds[0][2]), 5)
        self.world.fixtures.append(fdict)
        self.world.surfaces.extend(surfs)
        return {
            "ok": True,
            "fixture_id": fixture_id,
            "world_xy": fdict["world_xy"],
            "registered_surfaces": [s.name for s in surfs],
        }

    @scene_edit
    def tool_add_asset(
        self,
        asset_type: str,
        object_id: str,
        parent_id: str = "table",
        surface_name: str = "table_top",
        local_x: float = 0.0,
        local_y: float = 0.0,
        yaw_deg: float = 0.0,
        diameter_mm: float | None = None,
        height_mm: float | None = None,
        color_rgb: list[float] | None = None,
        material: str = "ceramic",
    ) -> dict[str, Any]:
        rgba = tuple(float(c) for c in (color_rgb or [0.22, 0.50, 0.85])[:3]) + (1.0,)
        if asset_type in self.catalog:
            entry = dict(self.catalog[asset_type])
        elif asset_type == "procedural_mug":
            sp = create_mug(self.assets_dir, name=object_id, diameter=float(diameter_mm or 76.0) / 1000.0, height=float(height_mm or 92.0) / 1000.0, material=material, color_rgba=rgba)
            self.asset_specs[object_id] = sp
            entry = sp.to_catalog_entry()
        elif asset_type == "procedural_bowl":
            sp = create_bowl(self.assets_dir, name=object_id, diameter=float(diameter_mm or 125.0) / 1000.0, height=float(height_mm or 55.0) / 1000.0, material=material, color_rgba=rgba)
            self.asset_specs[object_id] = sp
            entry = sp.to_catalog_entry()
        elif asset_type == "procedural_can":
            sp = create_cylinder_can(self.assets_dir, name=object_id, diameter=float(diameter_mm or 60.0) / 1000.0, height=float(height_mm or 85.0) / 1000.0, material=material, color_rgba=rgba)
            self.asset_specs[object_id] = sp
            entry = sp.to_catalog_entry()
        elif asset_type == "procedural_box":
            sp = create_box(self.assets_dir, name=object_id, width=float(diameter_mm or 62.0) / 1000.0, height=float(height_mm or 55.0) / 1000.0, material=material, color_rgba=rgba)
            self.asset_specs[object_id] = sp
            entry = sp.to_catalog_entry()
        elif asset_type == "procedural_tray":
            sp = create_tray(self.assets_dir, name=object_id, width=float(diameter_mm or 180.0) / 1000.0, material=material, color_rgba=rgba)
            self.asset_specs[object_id] = sp
            entry = sp.to_catalog_entry()
        else:
            return {"ok": False, "error": f"Unknown asset_type '{asset_type}'. Call list_available_assets first."}

        self.world.objects = [o for o in self.world.objects if o["id"] != object_id]
        self.world.placements = [p for p in self.world.placements if p.object_id != object_id]

        entry["id"] = object_id
        lo, hi = entry["bounds"]
        entry["diameter_m"] = round(2.0 * float(entry["radius"]), 4)
        entry["height_m"] = round(float(hi[2] - lo[2]), 4)
        pnode = PlacementNode(
            object_id=object_id,
            parent_id=parent_id,
            surface_name=surface_name,
            local_xy=[float(local_x), float(local_y)],
            yaw_rad=math.radians(float(yaw_deg)),
            relation="inside" if surface_name == "drawer_interior" else "on",
            free_body=True,
        )
        wxyz, _ = self.world.resolve_world_pose(pnode)
        self.world.objects.append(entry)
        self.world.placements.append(pnode)
        return {
            "ok": True,
            "object_id": object_id,
            "asset_type": asset_type,
            "resolved_world_surface_xyz": wxyz,
            "radius_mm": round(float(entry["radius"]) * 1000.0, 1),
            "height_mm": round(float(entry["height_m"]) * 1000.0, 1),
        }

    @scene_edit
    def tool_move_object(
        self,
        object_id: str,
        local_x: float,
        local_y: float,
        parent_id: str | None = None,
        surface_name: str | None = None,
        yaw_deg: float | None = None,
    ) -> dict[str, Any]:
        for f in self.world.fixtures:
            if f["id"] == object_id:
                f["world_xy"] = [round(float(local_x), 4), round(float(local_y), 4)]
                if yaw_deg is not None:
                    f["yaw_rad"] = round(math.radians(float(yaw_deg)), 5)
                return {"ok": True, "moved_fixture": object_id, "world_xy": f["world_xy"]}

        pnode = next((p for p in self.world.placements if p.object_id == object_id), None)
        if pnode is None:
            return {"ok": False, "error": f"Object '{object_id}' not found"}
        if parent_id is not None:
            pnode.parent_id = parent_id
        if surface_name is not None:
            pnode.surface_name = surface_name
        pnode.relation = "inside" if pnode.surface_name == "drawer_interior" else "on"
        pnode.local_xy = [float(local_x), float(local_y)]
        if yaw_deg is not None:
            pnode.yaw_rad = math.radians(float(yaw_deg))
        wxyz, _ = self.world.resolve_world_pose(pnode)
        return {"ok": True, "moved_object": object_id, "parent_id": pnode.parent_id, "surface_name": pnode.surface_name, "resolved_world_surface_xyz": wxyz}

    @scene_edit
    def tool_remove_object(self, object_id: str) -> dict[str, Any]:
        if any(p.parent_id == object_id for p in self.world.placements):
            return {"ok": False, "error": "Move dependent objects first"}
        self.asset_specs.pop(object_id, None)
        task = self.world.task
        if task and object_id in (task.target_id, task.destination_id):
            self.world.task = None
        n0 = len(self.world.objects) + len(self.world.fixtures)
        self.world.objects = [o for o in self.world.objects if o["id"] != object_id]
        self.world.placements = [p for p in self.world.placements if p.object_id != object_id]
        self.world.fixtures = [f for f in self.world.fixtures if f["id"] != object_id]
        self.world.surfaces = [s for s in self.world.surfaces if s.parent_id != object_id]
        n1 = len(self.world.objects) + len(self.world.fixtures)
        if n1 == n0:
            return {"ok": False, "error": f"'{object_id}' not found"}
        return {"ok": True, "removed": object_id}

    @scene_edit
    def tool_define_task(self, target_id: str, relation: str, destination_id: str, language: str) -> dict[str, Any]:
        ids = {o["id"] for o in self.world.objects} | {f["id"] for f in self.world.fixtures}
        if target_id not in ids:
            return {"ok": False, "error": f"target_id '{target_id}' not in world"}
        if destination_id not in ids:
            return {"ok": False, "error": f"destination_id '{destination_id}' not in world"}
        if target_id == destination_id:
            return {"ok": False, "error": "Choose two distinct endpoints"}
        if not language.strip() or relation not in {"on", "inside", "inside_drawer", "on_shelf"}:
            return {"ok": False, "error": "Define a nonempty task and a supported relation"}
        self.world.task = TaskSpec(language=language, target_id=target_id, destination_id=destination_id, relation=relation)
        return {"ok": True, "task": asdict(self.world.task)}

    def _entity_pose_and_radius(self, eid: str) -> tuple[np.ndarray, float, list[float]]:
        table_z = float(self.world.room.get("table_offset", [0.0, 0.0, 0.80])[2])
        for f in self.world.fixtures:
            if f["id"] == eid:
                lo, hi = f["bounds"]
                dims = [hi[i] - lo[i] for i in range(3)]
                pos = np.array([f["world_xy"][0], f["world_xy"][1], table_z + 0.5 * dims[2]], dtype=np.float64)
                return pos, float(f["radius"]), dims
        for o in self.world.objects:
            if o["id"] == eid:
                pnode = next(p for p in self.world.placements if p.object_id == eid)
                wxyz, _ = self.world.resolve_world_pose(pnode)
                lo, hi = o["bounds"]
                dims = [hi[i] - lo[i] for i in range(3)]
                pos = np.array([wxyz[0], wxyz[1], wxyz[2] + 0.5 * dims[2]], dtype=np.float64)
                return pos, float(o["radius"]), dims
        raise KeyError(f"Entity '{eid}' not found")

    def tool_inspect_scene_graph(self) -> dict[str, Any]:
        fixtures_out = []
        for f in self.world.fixtures:
            fixtures_out.append({
                "id": f["id"],
                "world_xy": f["world_xy"],
                "surfaces": [s.name for s in self.world.surfaces if s.parent_id == f["id"]],
            })
        objs_out = []
        for o in self.world.objects:
            pnode = next(p for p in self.world.placements if p.object_id == o["id"])
            wxyz, _ = self.world.resolve_world_pose(pnode)
            objs_out.append({
                "id": o["id"],
                "parent": f"{pnode.parent_id}/{pnode.surface_name}",
                "local_xy": [round(v, 4) for v in pnode.local_xy],
                "world_surface_xyz": wxyz,
                "radius_mm": round(float(o["radius"]) * 1000.0, 1),
            })
        return {
            "ok": True,
            "fixtures": fixtures_out,
            "objects": objs_out,
            "task": asdict(self.world.task) if self.world.task else None,
        }

    def tool_measure_distance(self, id_a: str, id_b: str) -> dict[str, Any]:
        pa, ra, da = self._entity_pose_and_radius(id_a)
        pb, rb, db = self._entity_pose_and_radius(id_b)
        d3 = float(np.linalg.norm(pa - pb))
        dxy = float(np.hypot(pa[0] - pb[0], pa[1] - pb[1]))
        dz = float(pb[2] - pa[2])
        clearance_xy = dxy - (ra + rb)
        return {
            "ok": True,
            "id_a": id_a,
            "id_b": id_b,
            "center_dist_3d_mm": round(d3 * 1000.0, 1),
            "center_dist_xy_mm": round(dxy * 1000.0, 1),
            "delta_z_mm": round(dz * 1000.0, 1),
            "horizontal_clearance_mm": round(clearance_xy * 1000.0, 1),
            "overlap_warning": clearance_xy < 0.005 and abs(dz) < 0.5 * (da[2] + db[2]),
        }

    def tool_observe_world(self, note: str = "") -> dict[str, Any]:
        if not self.world.objects:
            return {"ok": False, "error": "Add at least one object before calling observe_world."}
        sp = self._compile_spec_file(f"obs_{self.step_count}")
        diagnostic = None
        ad = make_video2sim_adapter(sp, camera_width=320, camera_height=320, horizon=50)
        try:
            try:
                obs = ad.reset("scene_factory:0", seed=self.world.seed)
            except ValueError as exc:
                if "settling checks" not in str(exc):
                    raise
                self.last_physics_ok = False
                diagnostic = str(exc)
                ad.close()
                ad = make_video2sim_adapter(sp, camera_width=320, camera_height=320,
                                            horizon=50, preview_only=True)
                obs = ad.reset("scene_factory:0", seed=self.world.seed)
            ov = Image.fromarray(obs.cameras["agentview"].rgb)
            wr = Image.fromarray(obs.cameras["robot0_eye_in_hand"].rgb)
            panel = Image.new("RGB", (640, 344), (20, 22, 28))
            panel.paste(ov, (0, 24))
            panel.paste(wr, (320, 24))
            dr = ImageDraw.Draw(panel)
            dr.text((8, 5), f"Step {self.step_count} | Front-Iso (agentview)", fill=(240, 240, 240))
            dr.text((328, 5), "Overhead / Wrist View", fill=(240, 240, 240))
            img_path = self.work_dir / f"eua_obs_step_{self.step_count:02d}.png"
            if diagnostic:
                dr.rectangle((0, 0, 639, 23), fill=(155, 38, 24))
                dr.text((8, 5), "UNSETTLED PREVIEW | repair collisions before verification", fill="white")
            panel.save(img_path)
            self.rendered_images.append(str(img_path))
            buf = io.BytesIO()
            panel.save(buf, format="JPEG", quality=85)
            b64 = base64.b64encode(buf.getvalue()).decode("ascii")
            return {
                "ok": True,
                "note": note, "preview_only": diagnostic is not None, "physics_error": diagnostic,
                "image_path": str(img_path),
                "views": ["agentview_front_iso", "wrist_overhead"],
                "_image_b64": b64,
            }
        finally:
            ad.close()

    def tool_verify_physics(self) -> dict[str, Any]:
        self.last_physics_ok = False
        if not self.world.objects:
            return {"ok": False, "error": "No objects in world to verify."}
        asset_errors: list[str] = []
        for aid, aspec in self.asset_specs.items():
            vr = validate_asset_spec(aspec)
            if not vr["valid"]:
                asset_errors.extend([f"{aid}: {e}" for e in vr["errors"]])

        sp = self._compile_spec_file(f"verify_{self.step_count}")
        ad = make_video2sim_adapter(sp, camera_width=128, camera_height=128, horizon=50)
        try:
            ad.reset("scene_factory:0", seed=self.world.seed)
            env = ad._env.env
            settle_res = settle(env)
            ok = bool(settle_res.get("ok")) and len(asset_errors) == 0
            self.last_physics_ok = ok
            return {
                "ok": ok,
                "settle": settle_res,
                "asset_probe_errors": asset_errors,
                "spec_path": str(sp),
            }
        finally:
            ad.close()

    def tool_check_reachability(self, object_id: str) -> dict[str, Any]:
        self.last_reachability.pop(object_id, None)
        if not any(o["id"] == object_id for o in self.world.objects):
            return {"ok": False, "error": f"Object '{object_id}' not found"}
        sp = self._compile_spec_file(f"reach_{self.step_count}")
        ad = make_video2sim_adapter(sp, camera_width=64, camera_height=64, horizon=50)
        try:
            obs = ad.reset("scene_factory:0", seed=self.world.seed)
            env = ad._env.env
            sim = env.sim
            model = sim.model._model
            ik_data = mujoco.MjData(model)
            ik_data.qpos[:] = sim.data.qpos
            arm = env.robots[0]
            joint_idx = np.asarray(arm._ref_joint_pos_indexes)
            dof_idx = np.asarray(arm._ref_joint_vel_indexes)
            joint_bounds = model.jnt_range[model.dof_jntid[dof_idx]].T
            site_id = arm.eef_site_id
            q_init = np.asarray(obs.robot_state.joint_positions["primary"], dtype=np.float64)

            bid = env._v2s_body_ids[object_id]
            meta = env._v2s_obj_meta[object_id]
            pos = sim.data.body_xpos[bid].copy()
            h = float(meta["bounds"][1][2] - meta["bounds"][0][2])
            grasp_pos = np.array([pos[0], pos[1], pos[2] + max(0.015, h * 0.45)], dtype=np.float64)
            approach_pos = grasp_pos + np.array([0.0, 0.0, 0.08], dtype=np.float64)
            rot = _top_down_rot(0.0)

            q_app, err_app = solve_panda_ik(model, ik_data, q_init, joint_idx, dof_idx, joint_bounds, site_id, approach_pos, rot)
            _, err_grp = solve_panda_ik(model, ik_data, q_app, joint_idx, dof_idx, joint_bounds, site_id, grasp_pos, rot)
            reachable = (err_grp < 0.012) and (err_app < 0.012)
            res = {
                "ok": True,
                "object_id": object_id,
                "reachable": reachable,
                "grasp_ik_err_mm": round(err_grp * 1000.0, 3),
                "approach_ik_err_mm": round(err_app * 1000.0, 3),
                "world_grasp_xyz": [round(float(v), 4) for v in grasp_pos],
            }
            self.last_reachability[object_id] = res
            return res
        finally:
            ad.close()

    def tool_checkpoint(self, label: str) -> dict[str, Any]:
        self.checkpoints[label] = copy.deepcopy((self.world, self.asset_specs))
        return {"ok": True, "checkpoint_saved": label, "total_checkpoints": len(self.checkpoints)}

    @scene_edit
    def tool_rollback(self, label: str) -> dict[str, Any]:
        if label not in self.checkpoints:
            return {"ok": False, "error": f"Unknown checkpoint '{label}'. Available: {list(self.checkpoints.keys())}"}
        self.world, self.asset_specs = copy.deepcopy(self.checkpoints[label])
        return {"ok": True, "rolled_back_to": label}


    @scene_edit
    def tool_compose_blender_asset(
        self,
        object_id: str,
        visual_name: str,
        profile_rz_mm: list[list[float]],
        local_x: float = 0.0,
        local_y: float = 0.0,
        parent_id: str = "table",
        surface_name: str = "table_top",
        color_rgb: list[float] | None = None,
        material: str = "ceramic",
        handle: dict[str, Any] | None = None,
        spout: dict[str, Any] | None = None,
        lid: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        from ..scene_factory.blender_bridge import build_asset_remote_matpool

        recipe: dict[str, Any] = {
            "name": object_id,
            "visual_name": visual_name,
            "material": material,
            "color_rgb": color_rgb or [0.18, 0.48, 0.82],
            "segments": 32,
            "profile_rz_mm": profile_rz_mm,
        }
        if handle:
            recipe["handle"] = handle
        if spout:
            recipe["spout"] = spout
        if lid:
            recipe["lid"] = lid

        specs = build_asset_remote_matpool(recipe, self.assets_dir / "blender_matpool")
        body_spec = specs[0]
        val_res = validate_asset_spec(body_spec)
        self.asset_specs[object_id] = body_spec
        entry = body_spec.to_catalog_entry()
        entry["id"] = object_id
        lo, hi = entry["bounds"]
        entry["diameter_m"] = round(2.0 * float(entry["radius"]), 4)
        entry["height_m"] = round(float(hi[2] - lo[2]), 4)

        self.world.objects = [o for o in self.world.objects if o["id"] != object_id]
        self.world.placements = [p for p in self.world.placements if p.object_id != object_id]
        pnode = PlacementNode(object_id=object_id, parent_id=parent_id, surface_name=surface_name, local_xy=[float(local_x), float(local_y)], free_body=True)
        wxyz, _ = self.world.resolve_world_pose(pnode)
        self.world.objects.append(entry)
        self.world.placements.append(pnode)
        if lid:
            if len(specs) != 2:
                raise ValueError("Missing requested lid")
            part = specs[1]
            if any(o["id"] == part.id for o in self.world.objects + self.world.fixtures):
                raise ValueError("Lid ID already in use")
            check = validate_asset_spec(part)
            if not check["valid"]:
                return {"ok": False, "errors": check["errors"]}
            self.asset_specs[part.id] = part
            child = part.to_catalog_entry()
            child["diameter_m"] = 2 * part.radius
            child["height_m"] = part.bounds[1][2] - part.bounds[0][2]
            self.world.objects.append(child)
            self.world.placements.append(PlacementNode(object_id=part.id, parent_id=object_id,
                                                       surface_name="rim"))
        return {
            "parts": [a.id for a in specs],
            "ok": bool(val_res["valid"]),
            "object_id": object_id,
            "resolved_world_surface_xyz": wxyz,
            "functional_probes": val_res["checks"].get("functional_probes"),
            "errors": val_res["errors"],
        }


    def tool_search_assets(self, query: str, role: str | None = None) -> dict[str, Any]:
        import re
        toks = set(re.findall(r"[a-z0-9_]+", query.lower()))
        hits = []
        for k, v in self.catalog.items():
            if role and v.get("role") != role:
                continue
            blob = f"{k} {v.get('visual_name', '')} {v.get('category', '')} {v.get('role', '')}".lower()
            score = sum(2 for t in toks if t in blob) + (1 if not toks else 0)
            if score > 0:
                lo, hi = v["bounds"]
                hits.append((score, {
                    "asset_type": k,
                    "role": v.get("role"),
                    "visual_name": v.get("visual_name"),
                    "dims_mm": [round((hi[i] - lo[i]) * 1000.0, 1) for i in range(3)],
                }))
        hits.sort(key=lambda x: (-x[0], x[1]["asset_type"]))
        return {"ok": True, "total_catalog_assets": len(self.catalog), "matches": [h[1] for h in hits[:15]]}

    def tool_set_relation(
        self,
        object_id: str,
        relation: str,
        anchor_id: str,
        distance_m: float | None = None,
        min_clearance_m: float = 0.045,
        anchor_b_id: str | None = None,
    ) -> dict[str, Any]:
        c = SpatialConstraint(
            object_id=object_id,
            relation=relation,
            anchor_id=anchor_id,
            distance_m=distance_m,
            min_clearance_m=float(min_clearance_m),
            anchor_b_id=anchor_b_id,
        )
        self.spatial_constraints.append(c)
        return {"ok": True, "constraint_count": len(self.spatial_constraints), "added": f"{object_id} {relation} {anchor_id}"}

    @scene_edit
    def tool_solve_layout(self, global_min_clearance_m: float = 0.035) -> dict[str, Any]:
        positions: dict[str, list[float]] = {}
        radii: dict[str, float] = {}
        fixed_ids: set[str] = set()
        for f in self.world.fixtures:
            positions[f["id"]] = list(f["world_xy"])
            radii[f["id"]] = float(f["radius"])
            fixed_ids.add(f["id"])
        for o in self.world.objects:
            pnode = next((p for p in self.world.placements if p.object_id == o["id"]), None)
            if pnode and pnode.parent_id == "table":
                positions[o["id"]] = list(pnode.local_xy)
                radii[o["id"]] = float(o["radius"])
        solved, info = solve_spatial_constraints(
            positions, radii, fixed_ids, self.spatial_constraints, global_min_clearance_m=float(global_min_clearance_m)
        )
        for pnode in self.world.placements:
            if pnode.parent_id == "table" and pnode.object_id in solved:
                pnode.local_xy = solved[pnode.object_id]
        return {"ok": bool(info["ok"]), "solver": info, "solved_xy": {k: v for k, v in solved.items() if k not in fixed_ids}}

    def tool_search_robocasa_kitchens(self, query: str = "", limit: int = 20) -> dict[str, Any]:
        from agentic_cap.eua_v2.robocasa_bridge import query_robocasa_catalog
        return query_robocasa_catalog(query=query, limit=int(limit))

    def tool_build_robocasa_kitchen_env(
        self,
        task: str = "OpenCabinet",
        layout_id: int = -1,
        style_id: int = -1,
        seed: int = 42,
        robot: str = "PandaOmron",
        obj_registries: str = "lightwheel",
    ) -> dict[str, Any]:
        from agentic_cap.eua_v2.robocasa_bridge import build_robocasa_kitchen
        out_dir = str(Path(self.work_dir) / f"robocasa_{task}_s{seed}")
        res = build_robocasa_kitchen(
            out_dir=out_dir,
            task=task,
            robot=robot,
            layout_id=int(layout_id),
            style_id=int(style_id),
            seed=int(seed),
            obj_registries=obj_registries,
        )
        if res.get("ok"):
            self.last_robocasa_env = res
            panel_p = res.get("panel_path")
            if panel_p and Path(panel_p).exists():
                self.rendered_images.append(panel_p)
                try:
                    import base64, io
                    from PIL import Image
                    im = Image.open(panel_p).convert("RGB")
                    im.thumbnail((1024, 512))
                    buf = io.BytesIO()
                    im.save(buf, format="JPEG", quality=82)
                    res["_image_b64"] = base64.b64encode(buf.getvalue()).decode("ascii")
                except Exception:
                    pass
        return res

    def tool_rc_create_world(
        self,
        task: str = "PickPlaceCounterToSink",
        layout_id: int = -1,
        style_id: int = -1,
        seed: int = 42,
        robot: str = "PandaOmron",
        obj_registries: str = "objaverse,lightwheel",
    ) -> dict[str, Any]:
        from agentic_cap.eua_v2.robocasa_bridge import rc_create_world
        wid = self.world.world_id
        res = rc_create_world(
            world_id=wid,
            work_dir=str(self.work_dir / f"rc_{wid}"),
            task=task,
            layout_id=int(layout_id),
            style_id=int(style_id),
            seed=int(seed),
            robot=robot,
            obj_registries=obj_registries,
        )
        if res.get("ok"):
            self.active_robocasa_world_id = wid
            self.last_robocasa_verification = None
            if res.get("panel_path"):
                self.rendered_images.append(res["panel_path"])
        return res

    def tool_rc_get_world_graph(self) -> dict[str, Any]:
        from agentic_cap.eua_v2.robocasa_bridge import rc_get_world_graph
        wid = getattr(self, "active_robocasa_world_id", None)
        if not wid:
            return {"ok": False, "error": "No active RoboCasa world. Call rc_create_world first."}
        return rc_get_world_graph(wid)

    def tool_rc_move_object(
        self,
        object_id: str,
        x: float | None = None,
        y: float | None = None,
        z: float | None = None,
        dx: float = 0.0,
        dy: float = 0.0,
        dz: float = 0.0,
        relation: str | None = None,
        anchor_id: str | None = None,
        distance_m: float = 0.12,
    ) -> dict[str, Any]:
        from agentic_cap.eua_v2.robocasa_bridge import rc_move_object
        wid = getattr(self, "active_robocasa_world_id", None)
        if not wid:
            return {"ok": False, "error": "No active RoboCasa world."}
        self.last_robocasa_verification = None
        return rc_move_object(wid, object_id, x=x, y=y, z=z, dx=dx, dy=dy, dz=dz, relation=relation, anchor_id=anchor_id, distance_m=distance_m)

    def tool_rc_set_fixture_state(self, fixture_id: str, open_fraction: float = 0.75) -> dict[str, Any]:
        from agentic_cap.eua_v2.robocasa_bridge import rc_set_fixture_state
        wid = getattr(self, "active_robocasa_world_id", None)
        if not wid:
            return {"ok": False, "error": "No active RoboCasa world."}
        self.last_robocasa_verification = None
        return rc_set_fixture_state(wid, fixture_id, open_fraction=float(open_fraction))

    def tool_rc_snapshot(self, label: str) -> dict[str, Any]:
        from agentic_cap.eua_v2.robocasa_bridge import rc_snapshot
        wid = getattr(self, "active_robocasa_world_id", None)
        if not wid:
            return {"ok": False, "error": "No active RoboCasa world."}
        return rc_snapshot(wid, label)

    def tool_rc_restore(self, label: str) -> dict[str, Any]:
        from agentic_cap.eua_v2.robocasa_bridge import rc_restore
        wid = getattr(self, "active_robocasa_world_id", None)
        if not wid:
            return {"ok": False, "error": "No active RoboCasa world."}
        self.last_robocasa_verification = None
        return rc_restore(wid, label)

    def tool_rc_diff_world(self, label_a: str, label_b: str | None = None) -> dict[str, Any]:
        from agentic_cap.eua_v2.robocasa_bridge import rc_diff_world
        wid = getattr(self, "active_robocasa_world_id", None)
        if not wid:
            return {"ok": False, "error": "No active RoboCasa world."}
        return rc_diff_world(wid, label_a, label_b)

    def tool_rc_verify_6layer(
        self,
        required_objects: list[str] | None = None,
        required_fixtures: list[str] | None = None,
        run_execution_check: bool = False,
    ) -> dict[str, Any]:
        from agentic_cap.eua_v2.robocasa_bridge import rc_verify_6layer
        wid = getattr(self, "active_robocasa_world_id", None)
        if not wid:
            return {"ok": False, "error": "No active RoboCasa world."}
        res = rc_verify_6layer(wid, required_objects=required_objects, required_fixtures=required_fixtures, run_execution_check=bool(run_execution_check))
        self.last_robocasa_verification = res
        return res

    def tool_rc_collect_data(self, out_subdir: str = "exact_world_dataset") -> dict[str, Any]:
        from agentic_cap.eua_v2.robocasa_bridge import rc_collect_from_world
        wid = getattr(self, "active_robocasa_world_id", None)
        if not wid:
            return {"ok": False, "error": "No active RoboCasa world."}
        res = rc_collect_from_world(wid, out_dir=str(self.work_dir / out_subdir), restore_after=True)
        if res.get("ok") and isinstance(getattr(self, "last_robocasa_verification", None), dict):
            self.last_robocasa_verification["execution_success"] = True
            self.last_robocasa_verification["dataset_accepted"] = True
        return res

    def tool_save_skill_memory(
        self,
        name: str,
        description: str,
        lessons: list[str],
        tags: list[str] | None = None,
    ) -> dict[str, Any]:
        if not self.acceptance()["ok"]:
            return {"error": "Incomplete scene checks", **self.acceptance()}
        entry = self.memory.save(
            name=name,
            description=description,
            tags=tags or ["eua_v2", "verified"],
            lessons=lessons,
            world_summary=self.tool_inspect_scene_graph(),
            verified_metrics={"physics_ok": True, "reachability": self.last_reachability},
        )
        return {"ok": True, "saved_skill_id": entry["skill_id"]}

