#!/usr/bin/env python3
"""Unified Multi-Room 3D Asset Catalog for EUA 3.3.

Indexes ALL 3D assets across 4 backends into a single searchable registry:
  1. gso_non_kitchen: Real 3D-scanned Google Scanned Objects (books, speakers, clocks,
     keyboards, mice, headsets, routers, vases, organizers, toys, storage bins, mugs)
     with automatic robosuite-compatible MJCF + bounding-site generation.
  2. parametric_furniture: 12 multi-part PBR-textured architectural furniture types
     (sofa, coffee_table, bookshelf, tv_console, study_desk, dining_table, chair,
     floor_lamp, rug, bed, nightstand, potted_plant) with named 3D support surfaces.
  3. robocasa_objects: 150 Objaverse + Lightwheel manipulable object categories.
  4. robocasa_fixtures & blender_custom: Kitchen fixtures, windows, and Matpool Blender 5.0 MJCFs.
"""
from __future__ import annotations

import json
import os
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

GSO_ROOT = Path("/home/li/projects/robocasa-ws/gso_assets/models")
ROBOCASA_OBJ_ROOT = Path("/home/li/projects/robocasa-ws/robocasa/robocasa/models/assets/objects")
ROBOCASA_FX_ROOT = Path("/home/li/projects/robocasa-ws/robocasa/robocasa/models/assets/fixtures")
BLENDER_CUSTOM_ROOT = Path("/home/li/projects/agentic-robotics/research/blender_4090_assets")
DEFAULT_CATALOG_PATH = Path("/home/li/projects/agentic-robotics/research/eua_unified_asset_catalog.json")

# Semantic tagging for downloaded GSO models
GSO_TAG_RULES: List[Tuple[str, str, List[str]]] = [
    ("book", r"(book|notebook|bookend)", ["living_room", "study", "bedroom"]),
    ("clock", r"(clock|alarm)", ["living_room", "study", "bedroom"]),
    ("speaker", r"(speaker|boom)", ["living_room", "study", "bedroom"]),
    ("keyboard", r"(keyboard)", ["study"]),
    ("mouse", r"(mouse)", ["study"]),
    ("headphone", r"(headset|headphone)", ["study", "living_room", "bedroom"]),
    ("plant_pot", r"(plant_container|urn|vase)", ["living_room", "study", "bedroom"]),
    ("desk_organizer", r"(organizer|pencil_case|tape)", ["study", "bedroom"]),
    ("electronics", r"(router|hard_drive|flashlight)", ["living_room", "study"]),
    ("decor_toy", r"(jenga|blocks|android_figure|cootie)", ["living_room", "bedroom"]),
    ("mug", r"(mug|cup|frother|ramekin)", ["living_room", "study", "kitchen"]),
    ("storage_bin", r"(storage_bin|box|hat)", ["living_room", "study", "bedroom"]),
]

FURNITURE_CATALOG_META: List[Dict[str, Any]] = [
    {"id": "sofa", "category": "sofa", "rooms": ["living_room", "open_living_kitchen"], "size": [2.05, 0.88, 0.82], "surfaces": ["seat"], "desc": "Modern 3-seat upholstered sofa with plush cushions, armrests, and throw pillows"},
    {"id": "coffee_table", "category": "coffee_table", "rooms": ["living_room", "open_living_kitchen"], "size": [1.15, 0.62, 0.46], "surfaces": ["top", "lower_shelf"], "desc": "Two-tier walnut/oak coffee table with upper tabletop and lower storage shelf"},
    {"id": "bookshelf", "category": "bookshelf", "rooms": ["living_room", "study", "bedroom", "open_living_kitchen"], "size": [1.00, 0.34, 1.75], "surfaces": ["level_1", "level_2", "level_3", "level_4", "top"], "desc": "4-tier open wooden bookcase with decorative book accents and interactive shelf surfaces"},
    {"id": "tv_console", "category": "tv_console", "rooms": ["living_room", "open_living_kitchen"], "size": [1.60, 0.44, 0.50], "surfaces": ["top"], "desc": "Low wide media console with cabinet doors, handles, open bay, and optional widescreen TV"},
    {"id": "study_desk", "category": "study_desk", "rooms": ["study", "bedroom"], "size": [1.35, 0.68, 0.75], "surfaces": ["top"], "desc": "Modern study/office desk with 3-drawer pedestal, steel legs, and optional monitor"},
    {"id": "dining_table", "category": "dining_table", "rooms": ["dining", "open_living_kitchen", "kitchen"], "size": [1.50, 0.88, 0.76], "surfaces": ["top"], "desc": "Solid wood 4-seat dining table"},
    {"id": "chair", "category": "chair", "rooms": ["study", "dining", "bedroom", "living_room"], "size": [0.46, 0.48, 0.86], "surfaces": ["seat"], "desc": "Wooden frame chair with upholstered seat cushion and backrest"},
    {"id": "floor_lamp", "category": "floor_lamp", "rooms": ["living_room", "study", "bedroom", "open_living_kitchen"], "size": [0.38, 0.38, 1.62], "surfaces": [], "desc": "Tall Scandinavian floor lamp with linen shade and warm glowing bulb"},
    {"id": "rug", "category": "rug", "rooms": ["living_room", "study", "bedroom", "open_living_kitchen"], "size": [2.30, 1.65, 0.008], "surfaces": ["top"], "desc": "Low-profile woven area rug with contrasting border"},
    {"id": "bed", "category": "bed", "rooms": ["bedroom"], "size": [1.65, 2.05, 0.95], "surfaces": ["mattress"], "desc": "Modern double bed with upholstered headboard, mattress, folded duvet, and 2 pillows"},
    {"id": "nightstand", "category": "nightstand", "rooms": ["bedroom"], "size": [0.50, 0.42, 0.54], "surfaces": ["top"], "desc": "Two-drawer bedside nightstand with metal pulls"},
    {"id": "potted_plant", "category": "potted_plant", "rooms": ["living_room", "study", "bedroom", "open_living_kitchen"], "size": [0.34, 0.34, 0.72], "surfaces": [], "desc": "Ceramic planter pot with multi-leaf indoor green foliage"},
]


def _obj_bbox(obj_path: Path) -> Tuple[List[float], List[float]]:
    """Compute axis-aligned (min_xyz, max_xyz) from a Wavefront .obj file."""
    mn = [1e9, 1e9, 1e9]
    mx = [-1e9, -1e9, -1e9]
    found = False
    with open(obj_path, "r", errors="ignore") as f:
        for line in f:
            if line.startswith("v "):
                parts = line.split()
                if len(parts) >= 4:
                    x, y, z = float(parts[1]), float(parts[2]), float(parts[3])
                    if x < mn[0]: mn[0] = x
                    if y < mn[1]: mn[1] = y
                    if z < mn[2]: mn[2] = z
                    if x > mx[0]: mx[0] = x
                    if y > mx[1]: mx[1] = y
                    if z > mx[2]: mx[2] = z
                    found = True
    if not found:
        return [-0.05, -0.05, 0.0], [0.05, 0.05, 0.10]
    return mn, mx


def ensure_robosuite_gso_mjcf(model_dir: Path, scale: float = 1.0) -> Path:
    """Wrap a Google Scanned Objects model.xml into a robosuite-compatible MJCF with <body name='object'> & sites."""
    out_xml = model_dir / "robosuite_object.xml"
    if out_xml.exists():
        return out_xml

    src_xml = model_dir / "model.xml"
    obj_path = model_dir / "model.obj"
    mn, mx = _obj_bbox(obj_path)
    cx = 0.5 * (mn[0] + mx[0]) * scale
    cy = 0.5 * (mn[1] + mx[1]) * scale
    cz_min = mn[2] * scale
    cz_max = mx[2] * scale
    rx = max(0.02, 0.5 * (mx[0] - mn[0]) * scale)
    ry = max(0.02, 0.5 * (mx[1] - mn[1]) * scale)
    rad = max(rx, ry)

    # Shift mesh inside object body so bottom rests at z=0 and XY is centered at (0,0)
    dx, dy, dz = -cx, -cy, -cz_min
    height = max(0.02, cz_max - cz_min)

    # Collect visual & collision meshes from directory
    coll_objs = sorted([p.name for p in model_dir.glob("model_collision_*.obj")])
    tex_file = "texture.png" if (model_dir / "texture.png").exists() else ""

    lines = ['<mujoco model="gso_object">', '  <asset>']
    if tex_file:
        lines.append(f'    <texture type="2d" name="tex" file="{(model_dir / tex_file).resolve()}"/>')
        lines.append('    <material name="mat_vis" texture="tex" specular="0.35" shininess="0.35"/>')
    else:
        lines.append('    <material name="mat_vis" rgba="0.72 0.72 0.75 1" specular="0.3" shininess="0.3"/>')
    s_str = f"{scale:.4f} {scale:.4f} {scale:.4f}"
    lines.append(f'    <mesh name="vis_mesh" file="{obj_path.resolve()}" scale="{s_str}"/>')
    for idx, cname in enumerate(coll_objs[:16]):
        lines.append(f'    <mesh name="col_{idx}" file="{(model_dir / cname).resolve()}" scale="{s_str}"/>')
    lines.append('  </asset>')
    lines.append('  <worldbody>')
    lines.append('    <body>')
    lines.append('      <body name="object">')
    lines.append(f'        <geom name="vis" type="mesh" mesh="vis_mesh" material="mat_vis" pos="{dx:.5f} {dy:.5f} {dz:.5f}" contype="0" conaffinity="0" group="1"/>')
    if coll_objs:
        for idx in range(min(len(coll_objs), 16)):
            lines.append(
                f'        <geom name="col_{idx}" type="mesh" mesh="col_{idx}" pos="{dx:.5f} {dy:.5f} {dz:.5f}" '
                f'solimp="0.998 0.998 0.001" solref="0.001 1" density="350" friction="0.95 0.3 0.1" group="0" rgba="0.5 0.5 0.5 0"/>'
            )
    else:
        lines.append(
            f'        <geom name="col_box" type="box" size="{rx:.4f} {ry:.4f} {height/2:.4f}" pos="0 0 {height/2:.4f}" '
            f'density="350" friction="0.95 0.3 0.1" group="0" rgba="0.5 0.5 0.5 0"/>'
        )
    lines.append('      </body>')
    lines.append('      <site name="bottom_site" pos="0 0 0" rgba="0 0 0 0" size="0.005"/>')
    lines.append(f'      <site name="top_site" pos="0 0 {height:.5f}" rgba="0 0 0 0" size="0.005"/>')
    lines.append(f'      <site name="horizontal_radius_site" pos="{rad:.5f} 0 0" rgba="0 0 0 0" size="0.005"/>')
    lines.append('    </body>')
    lines.append('  </worldbody>')
    lines.append('</mujoco>')
    out_xml.write_text("\n".join(lines), encoding="utf-8")
    return out_xml


def build_unified_catalog(save_path: Path = DEFAULT_CATALOG_PATH) -> Dict[str, Any]:
    """Scan all 4 asset roots on Thor and persist the unified JSON catalog."""
    entries: List[Dict[str, Any]] = []

    # 1. Parametric PBR Architectural Furniture (12 non-kitchen/multi-room types)
    for fm in FURNITURE_CATALOG_META:
        entries.append({
            "id": f"furniture:{fm['id']}",
            "name": fm["id"],
            "category": fm["category"],
            "kind": "furniture",
            "source": "parametric_furniture",
            "rooms": fm["rooms"],
            "size_m": fm["size"],
            "support_surfaces": fm["surfaces"],
            "description": fm["desc"],
            "spawn_method": "furniture_library",
        })

    # 2. Downloaded Real 3D-Scanned Google Scanned Objects (non-kitchen household objects)
    gso_count = 0
    if GSO_ROOT.exists():
        for mdir in sorted(GSO_ROOT.iterdir()):
            if not mdir.is_dir() or not (mdir / "model.obj").exists():
                continue
            mname = mdir.name
            cat, rooms = "household_item", ["living_room", "study", "bedroom"]
            for cname, pat, rtags in GSO_TAG_RULES:
                if re.search(pat, mname, re.I):
                    cat, rooms = cname, rtags
                    break
            mn, mx = _obj_bbox(mdir / "model.obj")
            sz = [round(mx[i] - mn[i], 3) for i in range(3)]
            rs_xml = ensure_robosuite_gso_mjcf(mdir)
            entries.append({
                "id": f"gso:{mname}",
                "name": mname,
                "category": cat,
                "kind": "object",
                "source": "gso_non_kitchen",
                "rooms": rooms,
                "size_m": sz,
                "mjcf_path": str(rs_xml),
                "spawn_method": "custom_mjcf",
            })
            gso_count += 1

    # 3. RoboCasa Objaverse + Lightwheel Object Categories
    rc_obj_cats = 0
    rc_obj_instances = 0
    for reg_name in ("objaverse", "lightwheel"):
        rdir = ROBOCASA_OBJ_ROOT / reg_name
        if not rdir.exists():
            continue
        for cdir in sorted(rdir.iterdir()):
            if not cdir.is_dir():
                continue
            insts = [p for p in cdir.iterdir() if p.is_dir()]
            rc_obj_cats += 1
            rc_obj_instances += len(insts)
            rooms = ["kitchen", "open_living_kitchen"]
            if cdir.name in ("mug", "cup", "coffee_cup", "bowl", "apple", "banana", "candle", "bottled_water", "can", "boxed_drink", "plate", "tray", "teapot", "kettle"):
                rooms = ["kitchen", "living_room", "study", "open_living_kitchen"]
            entries.append({
                "id": f"robocasa_{reg_name}:{cdir.name}",
                "name": cdir.name,
                "category": cdir.name,
                "kind": "object",
                "source": f"robocasa_{reg_name}",
                "rooms": rooms,
                "instance_count": len(insts),
                "spawn_method": "robocasa_group",
            })

    # 4. RoboCasa Architectural Fixtures & Windows
    rc_fx_count = 0
    if ROBOCASA_FX_ROOT.exists():
        for fdir in sorted(ROBOCASA_FX_ROOT.iterdir()):
            if not fdir.is_dir() or fdir.name == "fixture_registry":
                continue
            insts = [p for p in fdir.iterdir() if p.is_dir()]
            rc_fx_count += 1
            rooms = ["kitchen", "living_room", "study", "bedroom", "open_living_kitchen"] if fdir.name in ("windows", "accessories") else ["kitchen", "open_living_kitchen"]
            entries.append({
                "id": f"robocasa_fixture:{fdir.name}",
                "name": fdir.name,
                "category": fdir.name,
                "kind": "fixture",
                "source": "robocasa_fixtures",
                "rooms": rooms,
                "instance_count": len(insts),
                "spawn_method": "room_compiler",
            })

    # 5. Matpool RTX 3090 Blender 5.0 Custom Assets
    blender_count = 0
    if BLENDER_CUSTOM_ROOT.exists():
        for xml_p in sorted(BLENDER_CUSTOM_ROOT.rglob("*.xml")):
            if "collision" in xml_p.name.lower():
                continue
            entries.append({
                "id": f"blender:{xml_p.stem}",
                "name": xml_p.stem,
                "category": xml_p.stem,
                "kind": "object",
                "source": "blender_custom",
                "rooms": ["kitchen", "living_room", "study", "open_living_kitchen"],
                "mjcf_path": str(xml_p),
                "spawn_method": "custom_mjcf",
            })
            blender_count += 1

    summary = {
        "total_catalog_entries": len(entries),
        "parametric_furniture_types": len(FURNITURE_CATALOG_META),
        "gso_non_kitchen_models": gso_count,
        "robocasa_object_categories": rc_obj_cats,
        "robocasa_object_instances": rc_obj_instances,
        "robocasa_fixture_families": rc_fx_count,
        "blender_custom_assets": blender_count,
        "supported_room_types": ["kitchen", "living_room", "study", "bedroom", "open_living_kitchen", "custom"],
    }
    catalog = {"schema": "eua_asset_catalog.v1", "summary": summary, "entries": entries}
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text(json.dumps(catalog, indent=2, ensure_ascii=False), encoding="utf-8")
    return catalog


def load_catalog(path: Path = DEFAULT_CATALOG_PATH) -> Dict[str, Any]:
    if not path.exists():
        return build_unified_catalog(path)
    return json.loads(path.read_text(encoding="utf-8"))


def search_catalog(
    query: str = "",
    room_type: str = "",
    source: str = "",
    kind: str = "",
    limit: int = 30,
) -> Dict[str, Any]:
    cat = load_catalog()
    q = query.strip().lower()
    rt = room_type.strip().lower()
    src = source.strip().lower()
    kd = kind.strip().lower()
    hits = []
    for e in cat["entries"]:
        if rt and rt not in [r.lower() for r in e.get("rooms", [])]:
            continue
        if src and src not in e.get("source", "").lower():
            continue
        if kd and kd != e.get("kind", "").lower():
            continue
        if q:
            hay = f"{e.get('id','')} {e.get('name','')} {e.get('category','')} {e.get('description','')}".lower()
            if q not in hay:
                continue
        hits.append(e)
    return {
        "ok": True,
        "summary": cat["summary"],
        "total_matches": len(hits),
        "matches": hits[: max(1, int(limit))],
    }


def resolve_gso_mjcf(query: str) -> Optional[Dict[str, Any]]:
    """Find the best matching real 3D-scanned GSO MJCF asset by category or substring."""
    cat = load_catalog()
    q = query.strip().lower()
    # Exact category match first
    for e in cat["entries"]:
        if e.get("source") == "gso_non_kitchen" and e.get("category", "").lower() == q:
            return e
    # Substring match on id/name/category
    for e in cat["entries"]:
        if e.get("source") in ("gso_non_kitchen", "blender_custom"):
            hay = f"{e.get('id','')} {e.get('name','')} {e.get('category','')}".lower()
            if q in hay:
                return e
    return None


if __name__ == "__main__":
    c = build_unified_catalog()
    print(json.dumps(c["summary"], indent=2, ensure_ascii=False))
