#!/usr/bin/env python3
"""From-Scratch Compositional Room Compiler for EUA 3.2 (MuJoCo 3.3.1 + RoboCasa Atomic Fixtures).

Starts from a 100% BLANK FLOOR (`empty_kitchen_arena.xml`) with ZERO preset layout templates.
Compiles high-level architectural specifications (room dimensions, north/west/east walls,
central island, base fixtures, upper cabinets/microwaves, countertop appliances, stools)
into a physically valid, articulated RoboCasa/MuJoCo layout_config dict.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional


DEFAULT_WIDTHS = {
    "counter": 0.90,
    "sink": 0.95,
    "stove": 0.76,
    "fridge": 0.90,
    "dishwasher": 0.65,
    "hinge_cabinet": 0.90,
    "microwave": 0.76,
    "open_cabinet": 0.80,
}


class CompositionalRoomSpec:
    """Mutable architectural room specification built from scratch (empty floor -> full room)."""

    def __init__(
        self,
        width_m: float = 4.2,
        depth_m: float = 3.6,
        height_m: float = 3.0,
        style_id: int = 1,
    ):
        self.width_m = max(2.8, float(width_m))
        self.depth_m = max(2.6, float(depth_m))
        self.height_m = max(2.6, float(height_m))
        self.style_id = int(style_id)
        self.zones: Dict[str, Dict[str, Any]] = {}
        self.stools: List[Dict[str, Any]] = []
        self.objects: List[Dict[str, Any]] = []

    def add_wall_zone(
        self,
        wall: str = "north",
        bottom_items: Optional[List[Dict[str, Any]]] = None,
        top_items: Optional[List[Dict[str, Any]]] = None,
        appliances: Optional[List[Dict[str, Any]]] = None,
        start_offset_m: float = 0.0,
    ) -> Dict[str, Any]:
        """Declare a wall zone ('north', 'west', 'east', or 'island') from scratch."""
        w = wall.strip().lower()
        if w not in ("north", "west", "east", "island"):
            raise ValueError(f"Unsupported wall '{wall}'. Use north | west | east | island.")
        self.zones[w] = {
            "wall": w,
            "bottom": bottom_items or [],
            "top": top_items or [],
            "appliances": appliances or [],
            "start_offset_m": float(start_offset_m),
        }
        return {"ok": True, "wall": w, "bottom_count": len(bottom_items or []), "top_count": len(top_items or [])}

    def add_stool(self, x: float, y: float, yaw_deg: float = 0.0) -> None:
        self.stools.append({"x": float(x), "y": float(y), "yaw": math.radians(float(yaw_deg))})

    def add_object(self, category: str, name: Optional[str] = None, wall: str = "north") -> None:
        oid = name or f"{category}_{len(self.objects) + 1:02d}"
        self.objects.append({"name": oid, "category": category, "wall": wall})

    def _build_room_shell(self) -> Dict[str, Any]:
        W, D, H = self.width_m, self.depth_m, self.height_m
        hx, hy, hz = W / 2.0, D / 2.0, H / 2.0
        walls = [
            # North (main) wall at y = 0, x in [0, W]
            {"name": "wall_main", "type": "wall", "size": [hx, hz, 0.02], "pos": [hx, 0.0, hz]},
            {"name": "wall_main_backing", "type": "wall", "backing": True, "backing_extended": [True, True], "size": [hx, hz, 0.1], "pos": [hx, 0.0, hz]},
            # West (left) wall at x = 0, y in [-D, 0]
            {"name": "wall_left", "type": "wall", "wall_side": "left", "size": [hy, hz, 0.02], "pos": [0.0, -hy, hz]},
            {"name": "wall_left_backing", "type": "wall", "backing": True, "wall_side": "left", "backing_extended": [True, True], "size": [hy, hz, 0.1], "pos": [0.0, -hy, hz]},
            # East (right) wall at x = W, y in [-D, 0]
            {"name": "wall_right", "type": "wall", "wall_side": "right", "size": [hy, hz, 0.02], "pos": [W, -hy, hz]},
            {"name": "wall_right_backing", "type": "wall", "backing": True, "wall_side": "right", "backing_extended": [True, True], "size": [hy, hz, 0.1], "pos": [W, -hy, hz]},
            # South (front enclosing) wall at y = -D
            {"name": "wall_front", "type": "wall", "enclosing_wall": True, "wall_side": "back", "size": [hx, hz, 0.02], "pos": [hx, -D, hz]},
            {"name": "wall_front_backing", "type": "wall", "enclosing_wall": True, "backing": True, "wall_side": "front", "size": [hx, hz, 0.1], "pos": [hx, -D, hz]},
        ]
        floors = [
            {"name": "floor_1", "type": "floor", "size": [hx, hy, 0.02], "pos": [hx, -hy, 0.0]},
            {"name": "floor_1_backing", "type": "floor", "backing": True, "size": [hx, hy, 0.1], "pos": [hx, -hy, 0.0]},
        ]
        floor_acc = []
        for idx, st in enumerate(self.stools):
            floor_acc.append({
                "name": f"stool_{idx + 1}",
                "type": "stool",
                "attach_to": "floor_1",
                "z_rot": st["yaw"],
                "pos": [st["x"], st["y"], None],
            })
        wall_acc = [
            {"name": "outlet_main_1", "type": "wall_accessory", "attach_to": "wall_main", "pos": [round(W * 0.28, 3), None, 1.12]},
            {"name": "outlet_main_2", "type": "wall_accessory", "attach_to": "wall_main", "pos": [round(W * 0.72, 3), None, 1.12]},
            {"name": "light_switch_left", "type": "wall_accessory", "config_name": "light_switch", "attach_to": "wall_left", "pos": [None, round(-D * 0.25, 3), 1.42]},
        ]
        shell: Dict[str, Any] = {"walls": walls, "floor": floors, "wall_accessories": wall_acc}
        if floor_acc:
            shell["floor_accessories"] = floor_acc
        return shell

    def _compile_zone(self, wall: str, zone: Dict[str, Any]) -> Dict[str, Any]:
        W, D = self.width_m, self.depth_m
        # Local group coordinates: items run along +X, back against local Y=0, front at local Y=-depth
        if wall == "north":
            group_pos, z_rot = [0.0, 0.0], 0.0
            max_span = W
        elif wall == "west":
            group_pos, z_rot = [0.0, -D], math.pi / 2.0
            max_span = D
        elif wall == "east":
            group_pos, z_rot = [W, 0.0], -math.pi / 2.0
            max_span = D
        else:  # island in center of room facing north wall
            isl_w = sum(float(it.get("width", DEFAULT_WIDTHS.get(it.get("type", "counter"), 0.85))) for it in zone["bottom"]) or 1.6
            group_pos = [(W - isl_w) / 2.0, -min(D - 1.1, 2.05)]
            z_rot = 0.0
            max_span = W - 1.0

        bottom_row: List[Dict[str, Any]] = []
        bottom_cabs: List[Dict[str, Any]] = []
        top_row: List[Dict[str, Any]] = []
        accessories: List[Dict[str, Any]] = []

        cursor_x = float(zone.get("start_offset_m", 0.0))
        counter_depth = 0.65
        counter_h = 0.92
        counter_names: List[str] = []

        for idx, item in enumerate(zone["bottom"]):
            itype = str(item.get("type", "counter")).lower()
            w = float(item.get("width", DEFAULT_WIDTHS.get(itype, 0.85)))
            if cursor_x + w > max_span + 0.05:
                w = max(0.45, max_span - cursor_x)
            if w < 0.40:
                break
            cx = cursor_x + w / 2.0
            base_name = item.get("name") or f"{itype}_{idx + 1}"

            if itype == "counter":
                bottom_row.append({
                    "name": base_name,
                    "type": "counter",
                    "pos": [round(cx, 4), -counter_depth / 2.0, counter_h / 2.0],
                    "size": [round(w, 4), counter_depth, counter_h],
                    "hollow": [False, True],
                })
                counter_names.append(base_name)
                # Under-counter articulated drawer / cabinet stack
                levels = item.get("levels") or (["single_cabinet", "drawer"] if idx % 2 == 0 else ["drawer", "drawer", "drawer"])
                pcts = [round(1.0 / len(levels), 3)] * len(levels)
                pcts[-1] = round(1.0 - sum(pcts[:-1]), 3)
                bottom_cabs.append({
                    "name": f"stack_{idx + 1}",
                    "type": "stack",
                    "pos": [round(cx, 4), -0.30, 0.44],
                    "size": [round(max(0.40, w - 0.02), 4), 0.60, 0.84],
                    "levels": levels,
                    "percentages": pcts,
                })
            elif itype == "sink":
                c_name = f"counter_sink_{idx + 1}"
                s_name = item.get("name") or f"sink_{idx + 1}"
                bottom_row.append({
                    "name": s_name,
                    "type": "sink",
                    "pos": [round(cx, 4), -counter_depth / 2.0, counter_h - 0.14],
                    "size": [round(min(0.82, w - 0.10), 4), 0.50, 0.28],
                })
                bottom_row.append({
                    "name": c_name,
                    "type": "counter",
                    "pos": [round(cx, 4), -counter_depth / 2.0, counter_h / 2.0],
                    "size": [round(w, 4), counter_depth, counter_h],
                    "hollow": [True, True],
                    "interior_obj": s_name,
                    "obj_x_percent": 0.5,
                    "obj_y_percent": 0.5,
                })
                counter_names.append(c_name)
                bottom_cabs.append({
                    "name": f"sink_cab_{idx + 1}",
                    "type": "hinge_cabinet",
                    "pos": [round(cx, 4), -0.30, 0.44],
                    "size": [round(max(0.45, w - 0.02), 4), 0.60, 0.84],
                })
            elif itype == "stove":
                bottom_row.append({
                    "name": base_name,
                    "type": "stove",
                    "pos": [round(cx, 4), -0.33, 0.4575],
                    "size": [round(w, 4), 0.66, 0.915],
                })
            elif itype == "dishwasher":
                c_name = f"counter_dw_{idx + 1}"
                bottom_row.append({
                    "name": c_name,
                    "type": "counter",
                    "pos": [round(cx, 4), -counter_depth / 2.0, counter_h / 2.0],
                    "size": [round(w, 4), counter_depth, counter_h],
                    "hollow": [False, True],
                })
                counter_names.append(c_name)
                bottom_cabs.append({
                    "name": base_name,
                    "type": "dishwasher",
                    "pos": [round(cx, 4), -0.30, 0.44],
                    "size": [round(max(0.55, w - 0.02), 4), 0.60, 0.84],
                })
            elif itype == "fridge":
                bottom_row.append({
                    "name": base_name,
                    "type": "fridge_french_door",
                    "pos": [round(cx, 4), -0.38, 0.95],
                    "size": [round(w, 4), 0.76, 1.90],
                })

            cursor_x += w

        # Top row (upper cabinets & microwave, only on real walls, not island)
        if wall != "island":
            top_x = float(zone.get("start_offset_m", 0.0))
            for idx, item in enumerate(zone["top"]):
                itype = str(item.get("type", "hinge_cabinet")).lower()
                w = float(item.get("width", DEFAULT_WIDTHS.get(itype, 0.85)))
                if top_x + w > max_span + 0.05:
                    w = max(0.45, max_span - top_x)
                if w < 0.40:
                    break
                cx = top_x + w / 2.0
                tname = item.get("name") or f"{itype}_top_{idx + 1}"
                if itype == "microwave":
                    top_row.append({
                        "name": tname,
                        "type": "microwave",
                        "pos": [round(cx, 4), -0.22, 1.58],
                        "size": [round(w, 4), 0.44, 0.42],
                    })
                else:
                    top_row.append({
                        "name": tname,
                        "type": "hinge_cabinet" if itype != "open_cabinet" else "open_cabinet",
                        "pos": [round(cx, 4), -0.20, 1.84],
                        "size": [round(w, 4), 0.40, 0.88],
                    })
                top_x += w

        # Countertop appliances
        for idx, app in enumerate(zone["appliances"]):
            atype = str(app.get("type", "coffee_machine")).lower()
            target_c = app.get("counter") or (counter_names[idx % len(counter_names)] if counter_names else None)
            if target_c:
                grp_suffix = {"north": "main_group", "west": "left_group", "east": "right_group", "island": "island_group"}[wall]
                target_c_full = target_c if target_c.endswith(grp_suffix) else f"{target_c}_{grp_suffix}"
                accessories.append({
                    "name": app.get("name") or f"{atype}_{idx + 1}",
                    "type": atype,
                    "placement": {"fixture": target_c_full, "pos": [float(app.get("pos_x", 0.0)), float(app.get("pos_y", 0.5))]},
                })

        grp: Dict[str, Any] = {
            "group_origin": [0, 0],
            "group_pos": [round(group_pos[0], 4), round(group_pos[1], 4)],
            "group_z_rot": round(z_rot, 6),
        }
        if bottom_row:
            grp["bottom_row"] = bottom_row
        if bottom_cabs:
            grp["bottom_row_cabinets"] = bottom_cabs
        if top_row:
            grp["top_row"] = top_row
        if accessories:
            grp["accessories"] = accessories
        return grp

    def add_lived_in_decor(self, wall: str = "north", items: Optional[List[str]] = None) -> None:
        """Populate natural lived-in countertop decor (paper_towel, knife_block, dish_rack, plant, etc.)."""
        if wall not in self.zones:
            return
        decor_types = items or ["paper_towel", "knife_block", "utensil_holder"]
        apps = self.zones[wall].setdefault("appliances", [])
        for idx, dt in enumerate(decor_types):
            apps.append({"type": dt, "pos_x": -0.6 + 0.6 * (idx % 3), "pos_y": 0.65})

    def compile_layout_dict(self) -> Dict[str, Any]:
        layout: Dict[str, Any] = {"room": self._build_room_shell()}
        name_map = {"north": "main_group", "west": "left_group", "east": "right_group", "island": "island_group"}
        for wall, zone in self.zones.items():
            layout[name_map[wall]] = self._compile_zone(wall, zone)
        return layout
