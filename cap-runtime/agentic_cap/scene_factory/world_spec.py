"""Engine-agnostic WorldSpec, SupportSurface, PlacementNode, and TaskSpec.

Decouples EUA scene design from any single physics/rendering backend:
  EUA -> WorldSpec + AssetSpec + TaskSpec
         ├── MuJoCo Compiler (MjSpec / video2sim_env)
         ├── Blender Compiler (bpy headless)
         └── Genesis Compiler (future)
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class SupportSurface:
    name: str                        # e.g. "table_top", "level_1", "level_2", "drawer_interior", "cabinet_top"
    parent_id: str                   # e.g. "table", "kitchen_shelf", "drawer_cab"
    local_z: float                   # surface Z in parent local frame (meters above parent origin)
    bounds_xy: list[list[float]]     # [[xmin, ymin], [xmax, ymax]] usable region in parent local frame
    articulation_joint: str | None = None  # e.g. "drawer_slide" if surface moves with an articulated link
    surface_type: str = "planar"     # "planar" | "cavity" | "drawer"


@dataclass
class PlacementNode:
    object_id: str
    parent_id: str = "table"         # "table" or fixture/support id
    surface_name: str = "table_top"  # named SupportSurface on parent
    local_xy: list[float] = field(default_factory=lambda: [0.0, 0.0])
    yaw_rad: float = 0.0
    relation: str = "on"             # "on" | "inside"
    free_body: bool = True           # ALWAYS True for manipulands (real contact & friction, no fake weld!)


@dataclass
class TaskSpec:
    language: str
    target_id: str
    destination_id: str
    relation: str = "on"             # "on" | "inside" | "inside_drawer" | "on_shelf"
    subgoals: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class WorldSpec:
    schema: str = "world_spec.v2"
    world_id: str = "world_001"
    seed: int = 1
    room: dict[str, Any] = field(default_factory=lambda: {
        "type": "kitchen_tabletop",
        "table_full_size": [1.0, 1.0, 0.05],
        "table_offset": [0.0, 0.0, 0.80],
    })
    fixtures: list[dict[str, Any]] = field(default_factory=list)
    objects: list[dict[str, Any]] = field(default_factory=list)
    placements: list[PlacementNode] = field(default_factory=list)
    surfaces: list[SupportSurface] = field(default_factory=list)
    appearance: dict[str, Any] = field(default_factory=dict)
    physics_dr: dict[str, Any] = field(default_factory=dict)
    task: TaskSpec | None = None

    def resolve_world_pose(self, node: PlacementNode) -> tuple[list[float], float]:
        """Resolve a hierarchical PlacementNode (parent_id + surface_name + local_xy)
        into exact 3D world [x, y, surface_z] and world yaw_rad."""
        table_z = float(self.room.get("table_offset", [0.0, 0.0, 0.80])[2])
        if node.parent_id == "table":
            if node.surface_name != "table_top":
                raise ValueError("Use table_top on table")
            return [float(node.local_xy[0]), float(node.local_xy[1]), table_z], float(node.yaw_rad)

        if node.surface_name == "rim":
            body = next((o for o in self.objects if o["id"] == node.parent_id), None)
            parent = next((p for p in self.placements if p.object_id == node.parent_id), None)
            if not body or not parent or parent.surface_name == "rim" or node.local_xy != [0, 0]:
                raise ValueError("Lids require a non-nested body and zero local offset")
            pos, yaw = self.resolve_world_pose(parent)
            pos[2] += body["bounds"][1][2] - body["bounds"][0][2] + 0.003
            return pos, yaw + node.yaw_rad

        # Find parent fixture
        parent = next((f for f in self.fixtures if f["id"] == node.parent_id), None)
        if parent is None:
            raise ValueError(f"Unknown placement parent_id: {node.parent_id}")
        px, py = float(parent["world_xy"][0]), float(parent["world_xy"][1])
        pz = table_z + float(parent.get("spawn_z_offset", 0.001))
        pyaw = float(parent.get("yaw_rad", 0.0))

        # Find named surface on parent
        surf = next((s for s in self.surfaces if s.parent_id == node.parent_id and s.name == node.surface_name), None)
        if surf is None:
            # Fallback to parent geometry metadata
            geom = parent.get("geometry") or {}
            if node.surface_name == "level_1" and "support_surface_z" in geom:
                surf_z = float(geom["support_surface_z"][0])
            elif node.surface_name == "level_2" and "support_surface_z" in geom:
                surf_z = float(geom["support_surface_z"][-1])
            elif node.surface_name == "drawer_interior" and "drawer_floor_z" in geom:
                surf_z = float(geom["drawer_floor_z"])
            elif node.surface_name == "cabinet_top" and "top_surface_z" in geom:
                surf_z = float(geom["top_surface_z"])
            else:
                raise ValueError(f"Unknown surface '{node.surface_name}' on parent '{node.parent_id}'")
        else:
            surf_z = float(surf.local_z)

        lx, ly = float(node.local_xy[0]), float(node.local_xy[1])
        wx = px + lx * math.cos(pyaw) - ly * math.sin(pyaw)
        wy = py + lx * math.sin(pyaw) + ly * math.cos(pyaw)
        wz = pz + surf_z
        return [round(wx, 5), round(wy, 5), round(wz, 5)], float(pyaw + node.yaw_rad)

    def to_scene_factory_spec(self) -> dict[str, Any]:
        """Compile engine-agnostic WorldSpec into MuJoCo `scene_factory.v1` spec dict
        with exact 3D hierarchical spawn coordinates preserved."""
        table_z = float(self.room.get("table_offset", [0.0, 0.0, 0.80])[2])
        place_by_id = {p.object_id: p for p in self.placements}
        compiled_objs = []
        for obj in self.objects:
            oid = obj["id"]
            o = dict(obj)
            if oid in place_by_id:
                pnode = place_by_id[oid]
                wxyz_surf, wyaw = self.resolve_world_pose(pnode)
                lo_z = float(o["bounds"][0][2])
                o["world_xy"] = [wxyz_surf[0], wxyz_surf[1]]
                o["yaw_rad"] = wyaw
                # spawn_z_offset is relative to table_offset[2] in video2sim_env.py!
                o["spawn_z_offset"] = round((wxyz_surf[2] - table_z) + 0.003 - lo_z, 5)
                o["placement"] = asdict(pnode)
            compiled_objs.append(o)

        goal = {}
        lang = ""
        if self.task is not None:
            goal = {
                "relation": self.task.relation,
                "target_id": self.task.target_id,
                "destination_id": self.task.destination_id,
                "subgoals": self.task.subgoals,
            }
            lang = self.task.language

        return {
            "schema": "scene_factory.v1",
            "world_spec_version": self.schema,
            "seed": self.seed,
            "scene_name": self.world_id,
            "task_language": lang,
            "table": {
                "full_size": self.room.get("table_full_size", [1.0, 1.0, 0.05]),
                "offset": self.room.get("table_offset", [0.0, 0.0, 0.80]),
                "texture_path": self.room.get("table_texture_path"),
            },
            "appearance": self.appearance,
            "physics_dr": self.physics_dr,
            "fixtures": self.fixtures,
            "objects": compiled_objs,
            "support_surfaces": [asdict(s) for s in self.surfaces],
            "goal": goal,
        }
