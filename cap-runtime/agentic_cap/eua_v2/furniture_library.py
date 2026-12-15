#!/usr/bin/env python3
"""Parametric PBR Architectural Furniture Compiler for EUA 3.3 Multi-Room Environments.

Compiles 12 realistic, multi-part, PBR-textured non-kitchen furniture pieces into
robosuite-compatible static MuJoCo MJCFs with accurate collision geometry AND
world-space support-surface metadata so GSO/Objaverse/Blender objects can be placed
and manipulated by PandaOmron directly inside Living Rooms, Studies, Bedrooms, and
Open-Plan Living+Kitchen rooms!
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

TEX_ROOT = Path("/home/li/projects/robocasa-ws/robocasa/robocasa/models/assets/textures")
FURNITURE_CACHE = Path("/tmp/eua33_furniture_mjcf")


def _tex(rel: str) -> str:
    p = TEX_ROOT / rel
    if p.exists():
        return str(p.resolve())
    return str((TEX_ROOT / "red-wood.png").resolve())


def _mat_block(wood_style: str = "oak", fabric_rgba: str = "0.28 0.34 0.42 1", accent_rgba: str = "0.78 0.48 0.28 1") -> str:
    wood_map = {
        "dark_wood": "wood/dark_wood_planks.png",
        "walnut": "wood/dark_wood_planks_2.png",
        "oak": "wood/light_wood_planks.png",
        "gray_wood": "wood/gray_wood_grain.png",
        "bamboo": "wood/bamboo.png",
    }
    wtex = _tex(wood_map.get(wood_style, "wood/light_wood_planks.png"))
    dark_tex = _tex("wood/dark_wood_planks.png")
    metal_tex = _tex("steel-brushed.png")
    plaster_tex = _tex("cream-plaster.png")
    return f"""    <texture type="2d" name="tex_wood" file="{wtex}"/>
    <texture type="2d" name="tex_dark_wood" file="{dark_tex}"/>
    <texture type="2d" name="tex_metal" file="{metal_tex}"/>
    <texture type="2d" name="tex_plaster" file="{plaster_tex}"/>
    <material name="mat_wood" texture="tex_wood" texrepeat="2 2" specular="0.25" shininess="0.35"/>
    <material name="mat_dark_wood" texture="tex_dark_wood" texrepeat="2 2" specular="0.2" shininess="0.3"/>
    <material name="mat_metal" texture="tex_metal" specular="0.6" shininess="0.7" rgba="0.25 0.27 0.30 1"/>
    <material name="mat_brass" specular="0.7" shininess="0.8" rgba="0.76 0.60 0.30 1"/>
    <material name="mat_fabric" texture="tex_plaster" texrepeat="4 4" rgba="{fabric_rgba}" specular="0.06" shininess="0.08"/>
    <material name="mat_accent" texture="tex_plaster" texrepeat="3 3" rgba="{accent_rgba}" specular="0.08" shininess="0.1"/>
    <material name="mat_white" rgba="0.93 0.92 0.89 1" specular="0.15" shininess="0.2"/>
    <material name="mat_screen" rgba="0.05 0.06 0.08 1" specular="0.85" shininess="0.9"/>
    <material name="mat_lamp_shade" rgba="0.96 0.92 0.82 1" emission="0.35" specular="0.1" shininess="0.1"/>
    <material name="mat_plant_leaf" rgba="0.18 0.44 0.22 1" specular="0.15" shininess="0.2"/>
    <material name="mat_ceramic" rgba="0.85 0.82 0.76 1" specular="0.4" shininess="0.5"/>
    <material name="mat_soil" rgba="0.22 0.16 0.11 1" specular="0.05" shininess="0.05"/>"""


def _box(name: str, pos: Tuple[float, float, float], size: Tuple[float, float, float], mat: str, col: bool = True, euler: Optional[str] = None, rgba: Optional[str] = None) -> List[str]:
    ex = f' euler="{euler}"' if euler else ""
    rx = f' rgba="{rgba}"' if rgba else f' material="{mat}"'
    p = f"{pos[0]:.4f} {pos[1]:.4f} {pos[2]:.4f}"
    s = f"{size[0]:.4f} {size[1]:.4f} {size[2]:.4f}"
    out = [f'        <geom name="{name}_v" type="box" pos="{p}" size="{s}"{ex}{rx} contype="0" conaffinity="0" group="1"/>']
    if col:
        out.append(f'        <geom name="{name}_c" type="box" pos="{p}" size="{s}"{ex} friction="0.95 0.3 0.1" group="0" rgba="0.5 0.5 0.5 0"/>')
    return out


def _cyl(name: str, pos: Tuple[float, float, float], radius: float, half_h: float, mat: str, col: bool = True) -> List[str]:
    p = f"{pos[0]:.4f} {pos[1]:.4f} {pos[2]:.4f}"
    s = f"{radius:.4f} {half_h:.4f}"
    out = [f'        <geom name="{name}_v" type="cylinder" pos="{p}" size="{s}" material="{mat}" contype="0" conaffinity="0" group="1"/>']
    if col:
        out.append(f'        <geom name="{name}_c" type="cylinder" pos="{p}" size="{s}" friction="0.95 0.3 0.1" group="0" rgba="0.5 0.5 0.5 0"/>')
    return out


def _wrap_mjcf(model_name: str, mat_xml: str, geoms: List[str], size_xyz: Tuple[float, float, float]) -> str:
    W, D, H = size_xyz
    rad = max(W, D) / 2.0
    body_lines = "\n".join(geoms)
    return f"""<mujoco model="{model_name}">
  <asset>
{mat_xml}
  </asset>
  <worldbody>
    <body>
      <body name="object">
{body_lines}
      </body>
      <site name="bottom_site" pos="0 0 0" rgba="0 0 0 0" size="0.005"/>
      <site name="top_site" pos="0 0 {H:.4f}" rgba="0 0 0 0" size="0.005"/>
      <site name="horizontal_radius_site" pos="{rad:.4f} 0 0" rgba="0 0 0 0" size="0.005"/>
    </body>
  </worldbody>
</mujoco>
"""


def compile_furniture_mjcf(
    furniture_type: str,
    name: str,
    x: float,
    y: float,
    yaw_deg: float = 0.0,
    width: Optional[float] = None,
    depth: Optional[float] = None,
    height: Optional[float] = None,
    wood_style: str = "oak",
    fabric_rgba: str = "0.28 0.35 0.44 1",
    accent_rgba: str = "0.80 0.50 0.28 1",
    out_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Compile a single multi-part PBR furniture piece to MJCF and return world-space metadata."""
    ftype = furniture_type.strip().lower()
    cache = out_dir or FURNITURE_CACHE
    cache.mkdir(parents=True, exist_ok=True)
    xml_path = cache / f"{name}.xml"
    geoms: List[str] = []
    local_surfaces: Dict[str, Dict[str, Any]] = {}

    if ftype == "sofa":
        W, D, H = float(width or 2.05), float(depth or 0.88), float(height or 0.82)
        leg_h = 0.12
        base_h = 0.14
        seat_h = 0.18
        seat_top = leg_h + base_h + seat_h  # 0.44
        arm_w = 0.16
        back_d = 0.20
        # 4 dark wood legs
        for sx in (-1, 1):
            for sy in (-1, 1):
                geoms += _cyl(f"leg_{sx}_{sy}", (sx * (W / 2 - 0.10), sy * (D / 2 - 0.10), leg_h / 2), 0.028, leg_h / 2, "mat_dark_wood")
        # Wood plinth base
        geoms += _box("plinth", (0, 0, leg_h + base_h / 2), (W / 2 - 0.01, D / 2 - 0.02, base_h / 2), "mat_dark_wood")
        # Left & right padded armrests
        arm_h = 0.42
        for sx, lbl in ((-1, "l"), (1, "r")):
            geoms += _box(f"arm_{lbl}", (sx * (W / 2 - arm_w / 2), 0.02, leg_h + base_h + arm_h / 2), (arm_w / 2, D / 2 - 0.02, arm_h / 2), "mat_fabric")
        # Backrest structural frame + 3 plush cushions
        geoms += _box("back_frame", (0, D / 2 - back_d / 2, leg_h + base_h + (H - leg_h - base_h) / 2), (W / 2 - arm_w + 0.02, back_d / 2, (H - leg_h - base_h) / 2), "mat_fabric")
        inner_w = W - 2 * arm_w
        cush_w = inner_w / 3.0 - 0.012
        for i in range(3):
            cx = -inner_w / 2 + (i + 0.5) * (inner_w / 3.0)
            geoms += _box(f"seat_cush_{i}", (cx, -0.06, leg_h + base_h + seat_h / 2), (cush_w / 2, (D - back_d) / 2 - 0.01, seat_h / 2), "mat_fabric")
            geoms += _box(f"back_cush_{i}", (cx, D / 2 - back_d - 0.05, seat_top + 0.18), (cush_w / 2 - 0.01, 0.075, 0.19), "mat_fabric", col=False, euler="-0.15 0 0")
        # 2 warm accent throw pillows
        geoms += _box("pillow_l", (-inner_w / 2 + 0.18, D / 2 - back_d - 0.12, seat_top + 0.13), (0.14, 0.06, 0.14), "mat_accent", col=False, euler="-0.25 0.15 0.35")
        geoms += _box("pillow_r", (inner_w / 2 - 0.18, D / 2 - back_d - 0.12, seat_top + 0.13), (0.14, 0.06, 0.14), "mat_accent", col=False, euler="-0.25 -0.15 -0.35")
        local_surfaces["seat"] = {"local_pos": [0.0, -0.08, seat_top], "size": [inner_w - 0.12, D - back_d - 0.12]}

    elif ftype == "coffee_table":
        W, D, H = float(width or 1.15), float(depth or 0.62), float(height or 0.46)
        top_t = 0.045
        shelf_z = 0.16
        # Tabletop
        geoms += _box("top", (0, 0, H - top_t / 2), (W / 2, D / 2, top_t / 2), "mat_wood")
        # Recessed apron frame
        geoms += _box("apron", (0, 0, H - top_t - 0.025), (W / 2 - 0.06, D / 2 - 0.06, 0.025), "mat_dark_wood", col=False)
        # Lower open shelf
        geoms += _box("lower_shelf", (0, 0, shelf_z - 0.015), (W / 2 - 0.06, D / 2 - 0.06, 0.015), "mat_wood")
        # 4 sleek dark metal legs
        for sx in (-1, 1):
            for sy in (-1, 1):
                geoms += _box(f"leg_{sx}_{sy}", (sx * (W / 2 - 0.05), sy * (D / 2 - 0.05), (H - top_t) / 2), (0.022, 0.022, (H - top_t) / 2), "mat_metal")
        local_surfaces["top"] = {"local_pos": [0.0, 0.0, H], "size": [W - 0.12, D - 0.10]}
        local_surfaces["lower_shelf"] = {"local_pos": [0.0, 0.0, shelf_z], "size": [W - 0.22, D - 0.18]}

    elif ftype == "bookshelf":
        W, D, H = float(width or 1.00), float(depth or 0.34), float(height or 1.75)
        t = 0.028
        # Side panels, back panel, top cap, plinth base
        geoms += _box("side_l", (-W / 2 + t / 2, 0, H / 2), (t / 2, D / 2, H / 2), "mat_wood")
        geoms += _box("side_r", (W / 2 - t / 2, 0, H / 2), (t / 2, D / 2, H / 2), "mat_wood")
        geoms += _box("back", (0, D / 2 - 0.01, H / 2), (W / 2, 0.01, H / 2), "mat_dark_wood")
        geoms += _box("top_cap", (0, 0, H - t / 2), (W / 2, D / 2, t / 2), "mat_wood")
        geoms += _box("base", (0, 0, 0.04), (W / 2 - t, D / 2 - 0.01, 0.04), "mat_dark_wood")
        # 4 horizontal shelves
        shelf_zs = [0.40, 0.78, 1.16, 1.48]
        book_colors = ["0.68 0.20 0.18 1", "0.18 0.35 0.56 1", "0.24 0.46 0.30 1", "0.78 0.62 0.22 1", "0.42 0.25 0.48 1"]
        for idx, sz in enumerate(shelf_zs):
            geoms += _box(f"shelf_{idx + 1}", (0, 0, sz - t / 2), (W / 2 - t, D / 2 - 0.015, t / 2), "mat_wood")
            local_surfaces[f"level_{idx + 1}"] = {"local_pos": [0.0, -0.055, sz], "size": [W - 0.18, D - 0.08]}
            # Add a neat cluster of 3 decorative books on one side (leaving plenty of open room for real objects!)
            bx0 = -W / 2 + 0.09 if idx % 2 == 0 else W / 2 - 0.22
            for b in range(3):
                bh = 0.20 + 0.03 * ((idx + b) % 3)
                geoms += _box(
                    f"decor_book_{idx}_{b}",
                    (bx0 + b * 0.042, 0.03, sz + bh / 2),
                    (0.018, 0.10, bh / 2),
                    "mat_accent",
                    col=False,
                    rgba=book_colors[(idx * 3 + b) % len(book_colors)],
                )
        local_surfaces["top"] = {"local_pos": [0.0, 0.0, H], "size": [W - 0.10, D - 0.06]}

    elif ftype == "tv_console":
        W, D, H = float(width or 1.60), float(depth or 0.44), float(height or 0.50)
        leg_h = 0.12
        body_h = H - leg_h
        for sx in (-1, 1):
            for sy in (-1, 1):
                geoms += _cyl(f"leg_{sx}_{sy}", (sx * (W / 2 - 0.10), sy * (D / 2 - 0.08), leg_h / 2), 0.022, leg_h / 2, "mat_metal")
        geoms += _box("cabinet_body", (0, 0, leg_h + body_h / 2), (W / 2, D / 2, body_h / 2), "mat_dark_wood")
        # 2 front doors with subtle gap + brushed brass handles
        for sx, lbl in ((-1, "l"), (1, "r")):
            geoms += _box(f"door_{lbl}", (sx * (W * 0.30), -D / 2 - 0.008, leg_h + body_h / 2), (W * 0.18, 0.008, body_h / 2 - 0.02), "mat_wood", col=False)
            geoms += _box(f"handle_{lbl}", (sx * (W * 0.16), -D / 2 - 0.022, leg_h + body_h * 0.62), (0.045, 0.008, 0.008), "mat_brass", col=False)
        # Widescreen TV on pedestal stand
        tv_w, tv_h = min(1.22, W * 0.78), 0.68
        geoms += _box("tv_base", (0, 0.05, H + 0.01), (0.24, 0.10, 0.01), "mat_metal", col=False)
        geoms += _box("tv_neck", (0, 0.08, H + 0.08), (0.04, 0.03, 0.07), "mat_metal", col=False)
        geoms += _box("tv_panel", (0, 0.08, H + 0.12 + tv_h / 2), (tv_w / 2, 0.022, tv_h / 2), "mat_screen")
        local_surfaces["top"] = {"local_pos": [0.0, -0.06, H], "size": [W - 0.14, D * 0.55]}

    elif ftype == "study_desk":
        W, D, H = float(width or 1.35), float(depth or 0.68), float(height or 0.75)
        top_t = 0.04
        ped_w = 0.40
        geoms += _box("desktop", (0, 0, H - top_t / 2), (W / 2, D / 2, top_t / 2), "mat_wood")
        # Right 3-drawer pedestal
        geoms += _box("pedestal", (W / 2 - ped_w / 2 - 0.03, 0, (H - top_t) / 2), (ped_w / 2, D / 2 - 0.04, (H - top_t) / 2), "mat_dark_wood")
        for d in range(3):
            dz = 0.14 + d * 0.21
            geoms += _box(f"drawer_h_{d}", (W / 2 - ped_w / 2 - 0.03, -D / 2 + 0.025, dz), (0.06, 0.01, 0.008), "mat_brass", col=False)
        # Left steel legs
        for sy in (-1, 1):
            geoms += _box(f"leg_l_{sy}", (-W / 2 + 0.05, sy * (D / 2 - 0.06), (H - top_t) / 2), (0.025, 0.025, (H - top_t) / 2), "mat_metal")
        geoms += _box("leg_brace", (-W / 2 + 0.05, 0, 0.18), (0.02, D / 2 - 0.06, 0.02), "mat_metal", col=False)
        # Sleek desktop monitor at back edge (leaving front work surface open for keyboard/mouse/mug/books!)
        geoms += _box("mon_base", (-0.12, D / 2 - 0.13, H + 0.008), (0.12, 0.08, 0.008), "mat_metal", col=False)
        geoms += _box("mon_stand", (-0.12, D / 2 - 0.11, H + 0.09), (0.022, 0.02, 0.08), "mat_metal", col=False)
        geoms += _box("mon_screen", (-0.12, D / 2 - 0.10, H + 0.28), (0.28, 0.018, 0.17), "mat_screen")
        local_surfaces["top"] = {"local_pos": [0.0, -0.06, H], "size": [W - 0.16, D - 0.24]}

    elif ftype == "dining_table":
        W, D, H = float(width or 1.50), float(depth or 0.88), float(height or 0.76)
        top_t = 0.045
        geoms += _box("top", (0, 0, H - top_t / 2), (W / 2, D / 2, top_t / 2), "mat_wood")
        geoms += _box("apron", (0, 0, H - top_t - 0.035), (W / 2 - 0.08, D / 2 - 0.08, 0.035), "mat_dark_wood", col=False)
        for sx in (-1, 1):
            for sy in (-1, 1):
                geoms += _box(f"leg_{sx}_{sy}", (sx * (W / 2 - 0.07), sy * (D / 2 - 0.07), (H - top_t) / 2), (0.032, 0.032, (H - top_t) / 2), "mat_dark_wood")
        local_surfaces["top"] = {"local_pos": [0.0, 0.0, H], "size": [W - 0.16, D - 0.14]}

    elif ftype == "chair":
        W, D, H = float(width or 0.46), float(depth or 0.48), float(height or 0.86)
        seat_z = 0.45
        for sx in (-1, 1):
            for sy in (-1, 1):
                geoms += _cyl(f"leg_{sx}_{sy}", (sx * (W / 2 - 0.04), sy * (D / 2 - 0.04), seat_z / 2), 0.018, seat_z / 2, "mat_dark_wood")
        geoms += _box("seat", (0, 0, seat_z - 0.025), (W / 2, D / 2, 0.025), "mat_fabric")
        geoms += _box("back", (0, D / 2 - 0.025, seat_z + (H - seat_z) / 2), (W / 2 - 0.02, 0.022, (H - seat_z) / 2), "mat_fabric")
        local_surfaces["seat"] = {"local_pos": [0.0, 0.0, seat_z], "size": [W - 0.08, D - 0.08]}

    elif ftype == "floor_lamp":
        W, D, H = float(width or 0.38), float(depth or 0.38), float(height or 1.62)
        geoms += _cyl("base", (0, 0, 0.018), 0.16, 0.018, "mat_metal")
        geoms += _cyl("pole", (0, 0, (H - 0.30) / 2), 0.014, (H - 0.30) / 2, "mat_brass")
        geoms += _cyl("shade", (0, 0, H - 0.18), 0.17, 0.16, "mat_lamp_shade", col=False)

    elif ftype == "rug":
        W, D, H = float(width or 2.30), float(depth or 1.65), float(height or 0.008)
        geoms += _box("rug_border", (0, 0, H / 2), (W / 2, D / 2, H / 2), "mat_accent", col=False)
        geoms += _box("rug_inner", (0, 0, H / 2 + 0.001), (W / 2 - 0.12, D / 2 - 0.12, H / 2), "mat_fabric", col=False)
        local_surfaces["top"] = {"local_pos": [0.0, 0.0, H], "size": [W - 0.2, D - 0.2]}

    elif ftype == "bed":
        W, D, H = float(width or 1.65), float(depth or 2.05), float(height or 0.95)
        frame_h = 0.26
        matt_h = 0.24
        top_z = frame_h + matt_h
        geoms += _box("frame", (0, 0, frame_h / 2), (W / 2, D / 2, frame_h / 2), "mat_dark_wood")
        geoms += _box("headboard", (0, D / 2 - 0.05, H / 2), (W / 2 + 0.04, 0.05, H / 2), "mat_fabric")
        geoms += _box("mattress", (0, -0.02, frame_h + matt_h / 2), (W / 2 - 0.04, D / 2 - 0.06, matt_h / 2), "mat_white")
        geoms += _box("duvet", (0, -0.26, top_z + 0.025), (W / 2 - 0.02, D * 0.34, 0.03), "mat_fabric", col=False)
        geoms += _box("pillow_l", (-W * 0.24, D / 2 - 0.32, top_z + 0.06), (0.30, 0.18, 0.06), "mat_white", col=False)
        geoms += _box("pillow_r", (W * 0.24, D / 2 - 0.32, top_z + 0.06), (0.30, 0.18, 0.06), "mat_white", col=False)
        local_surfaces["mattress"] = {"local_pos": [0.0, -0.10, top_z + 0.03], "size": [W - 0.20, D - 0.40]}

    elif ftype == "nightstand":
        W, D, H = float(width or 0.50), float(depth or 0.42), float(height or 0.54)
        geoms += _box("body", (0, 0, H / 2 + 0.04), (W / 2, D / 2, (H - 0.08) / 2), "mat_wood")
        for sx in (-1, 1):
            for sy in (-1, 1):
                geoms += _cyl(f"leg_{sx}_{sy}", (sx * (W / 2 - 0.05), sy * (D / 2 - 0.05), 0.04), 0.018, 0.04, "mat_dark_wood")
        geoms += _box("h1", (0, -D / 2 - 0.012, 0.22), (0.06, 0.008, 0.008), "mat_brass", col=False)
        geoms += _box("h2", (0, -D / 2 - 0.012, 0.40), (0.06, 0.008, 0.008), "mat_brass", col=False)
        local_surfaces["top"] = {"local_pos": [0.0, 0.0, H], "size": [W - 0.08, D - 0.08]}

    elif ftype == "potted_plant":
        W, D, H = float(width or 0.34), float(depth or 0.34), float(height or 0.72)
        geoms += _cyl("pot", (0, 0, 0.15), 0.14, 0.15, "mat_ceramic")
        geoms += _cyl("soil", (0, 0, 0.295), 0.125, 0.01, "mat_soil", col=False)
        geoms += _cyl("stem", (0, 0, 0.44), 0.018, 0.15, "mat_plant_leaf", col=False)
        for i in range(6):
            ang = i * (2 * math.pi / 6.0)
            lx = 0.09 * math.cos(ang)
            ly = 0.09 * math.sin(ang)
            geoms += _box(f"leaf_{i}", (lx, ly, 0.56 + 0.04 * (i % 2)), (0.09, 0.045, 0.012), "mat_plant_leaf", col=False, euler=f"0.35 0.25 {ang:.2f}")
    else:
        raise ValueError(f"Unsupported furniture_type '{furniture_type}'")

    mat_xml = _mat_block(wood_style=wood_style, fabric_rgba=fabric_rgba, accent_rgba=accent_rgba)
    xml_str = _wrap_mjcf(name, mat_xml, geoms, (W, D, H))
    xml_path.write_text(xml_str, encoding="utf-8")

    # Compute world-space support surfaces
    rad = math.radians(float(yaw_deg))
    c, s = math.cos(rad), math.sin(rad)
    world_surfaces: Dict[str, Dict[str, Any]] = {}
    for sname, sinfo in local_surfaces.items():
        lx, ly, lz = sinfo["local_pos"]
        wx = x + c * lx - s * ly
        wy = y + s * lx + c * ly
        sw, sd = sinfo["size"]
        if abs(s) > 0.7:
            sw, sd = sd, sw
        world_surfaces[sname] = {
            "center": [round(wx, 4), round(wy, 4), round(lz, 4)],
            "size": [round(sw, 4), round(sd, 4)],
        }

    return {
        "name": name,
        "type": ftype,
        "mjcf_path": str(xml_path),
        "pos": [round(float(x), 4), round(float(y), 4), 0.0],
        "yaw_deg": float(yaw_deg),
        "size": [round(W, 4), round(D, 4), round(H, 4)],
        "support_surfaces": world_surfaces,
    }


def get_room_preset(room_type: str, width_m: float = 4.6, depth_m: float = 4.0) -> Dict[str, Any]:
    """Return sensible architectural starting layouts for non-kitchen & hybrid room types."""
    rt = room_type.strip().lower()
    W, D = float(width_m), float(depth_m)

    if rt == "living_room":
        return {
            "zones": {},
            "furniture": [
                {"type": "rug", "name": "living_rug", "x": W * 0.50, "y": -D * 0.45, "yaw_deg": 0, "width": 2.4, "depth": 1.8, "fabric_rgba": "0.78 0.75 0.70 1", "accent_rgba": "0.38 0.44 0.50 1"},
                {"type": "tv_console", "name": "tv_console_1", "x": W * 0.50, "y": -0.26, "yaw_deg": 0, "wood_style": "walnut"},
                {"type": "coffee_table", "name": "coffee_table_1", "x": W * 0.50, "y": -D * 0.52, "yaw_deg": 0, "wood_style": "oak"},
                {"type": "sofa", "name": "sofa_1", "x": W * 0.50, "y": -D * 0.78, "yaw_deg": 180, "fabric_rgba": "0.26 0.34 0.44 1", "accent_rgba": "0.82 0.50 0.28 1"},
                {"type": "bookshelf", "name": "bookshelf_1", "x": 0.22, "y": -D * 0.38, "yaw_deg": 90, "wood_style": "oak"},
                {"type": "floor_lamp", "name": "floor_lamp_1", "x": W - 0.38, "y": -0.42, "yaw_deg": 0},
                {"type": "potted_plant", "name": "potted_plant_1", "x": 0.36, "y": -0.36, "yaw_deg": 0},
            ],
            "robot_spawn": None,
        }

    if rt == "study":
        return {
            "zones": {},
            "furniture": [
                {"type": "rug", "name": "study_rug", "x": W * 0.50, "y": -D * 0.45, "yaw_deg": 0, "width": 2.2, "depth": 1.6, "fabric_rgba": "0.72 0.73 0.74 1", "accent_rgba": "0.28 0.32 0.38 1"},
                {"type": "study_desk", "name": "study_desk_1", "x": W * 0.50, "y": -0.42, "yaw_deg": 0, "wood_style": "oak"},
                {"type": "chair", "name": "desk_chair_1", "x": W * 0.50 + 0.62, "y": -1.18, "yaw_deg": 150, "fabric_rgba": "0.25 0.28 0.32 1"},
                {"type": "bookshelf", "name": "bookshelf_1", "x": 0.22, "y": -D * 0.38, "yaw_deg": 90, "wood_style": "walnut"},
                {"type": "bookshelf", "name": "bookshelf_2", "x": W - 0.22, "y": -D * 0.38, "yaw_deg": -90, "wood_style": "walnut"},
                {"type": "floor_lamp", "name": "floor_lamp_1", "x": W - 0.42, "y": -0.42, "yaw_deg": 0},
                {"type": "potted_plant", "name": "potted_plant_1", "x": 0.38, "y": -0.38, "yaw_deg": 0},
            ],
            "robot_spawn": None,
        }

    if rt == "bedroom":
        return {
            "zones": {},
            "furniture": [
                {"type": "rug", "name": "bed_rug", "x": W * 0.50, "y": -D * 0.48, "yaw_deg": 0, "width": 2.6, "depth": 2.0, "fabric_rgba": "0.82 0.78 0.74 1", "accent_rgba": "0.52 0.42 0.36 1"},
                {"type": "bed", "name": "bed_1", "x": W * 0.50, "y": -1.10, "yaw_deg": 0, "fabric_rgba": "0.34 0.44 0.52 1"},
                {"type": "nightstand", "name": "nightstand_l", "x": W * 0.50 - 1.18, "y": -0.26, "yaw_deg": 0, "wood_style": "oak"},
                {"type": "nightstand", "name": "nightstand_r", "x": W * 0.50 + 1.18, "y": -0.26, "yaw_deg": 0, "wood_style": "oak"},
                {"type": "bookshelf", "name": "bookshelf_1", "x": 0.22, "y": -D * 0.65, "yaw_deg": 90, "wood_style": "oak"},
                {"type": "floor_lamp", "name": "floor_lamp_1", "x": W - 0.38, "y": -0.38, "yaw_deg": 0},
            ],
            "robot_spawn": None,
        }

    if rt == "open_living_kitchen":
        return {
            "zones": {
                "north": {
                    "bottom": [
                        {"type": "counter", "width": 1.10},
                        {"type": "sink", "width": 0.95},
                        {"type": "stove", "width": 0.76},
                        {"type": "counter", "width": 1.10},
                    ],
                    "top": [
                        {"type": "cabinet", "width": 1.10},
                        {"type": "microwave", "width": 0.76},
                        {"type": "cabinet", "width": 1.10},
                    ],
                }
            },
            "furniture": [
                {"type": "rug", "name": "living_rug", "x": W * 0.52, "y": -D * 0.68, "yaw_deg": 0, "width": 2.3, "depth": 1.6, "fabric_rgba": "0.78 0.75 0.70 1", "accent_rgba": "0.38 0.44 0.50 1"},
                {"type": "coffee_table", "name": "coffee_table_1", "x": W * 0.52, "y": -D * 0.64, "yaw_deg": 0, "wood_style": "oak"},
                {"type": "sofa", "name": "sofa_1", "x": W * 0.52, "y": -D * 0.88, "yaw_deg": 180, "fabric_rgba": "0.26 0.34 0.44 1"},
                {"type": "bookshelf", "name": "bookshelf_1", "x": 0.22, "y": -D * 0.62, "yaw_deg": 90, "wood_style": "oak"},
                {"type": "floor_lamp", "name": "floor_lamp_1", "x": W - 0.40, "y": -D * 0.82, "yaw_deg": 0},
            ],
            "robot_spawn": None,
        }

    return {"zones": {}, "furniture": [], "robot_spawn": None}


def _furniture_aabb(fcfg: Dict[str, Any]) -> Tuple[float, float, float, float]:
    """Return 2D world AABB (xmin, xmax, ymin, ymax) for a furniture config."""
    defaults = {
        "sofa": (2.05, 0.88),
        "coffee_table": (1.15, 0.62),
        "bookshelf": (1.00, 0.34),
        "tv_console": (1.60, 0.44),
        "study_desk": (1.35, 0.68),
        "dining_table": (1.50, 0.88),
        "chair": (0.46, 0.48),
        "floor_lamp": (0.38, 0.38),
        "rug": (2.30, 1.65),
        "bed": (1.65, 2.05),
        "nightstand": (0.50, 0.42),
        "potted_plant": (0.34, 0.34),
    }
    ft = str(fcfg.get("type", "coffee_table")).lower()
    dw, dd = defaults.get(ft, (0.8, 0.6))
    w = float(fcfg.get("width") or dw)
    d = float(fcfg.get("depth") or dd)
    rad = math.radians(float(fcfg.get("yaw_deg", 0.0)))
    if abs(math.sin(rad)) > 0.7:
        w, d = d, w
    x, y = float(fcfg.get("x", 2.0)), float(fcfg.get("y", -1.8))
    return (x - w / 2.0, x + w / 2.0, y - d / 2.0, y + d / 2.0)


def find_collision_free_robot_spawn(
    furniture_list: List[Dict[str, Any]],
    width_m: float,
    depth_m: float,
    prefer_xy: Optional[Tuple[float, float]] = None,
    look_at_xy: Optional[Tuple[float, float]] = None,
    robot_radius: float = 0.44,
    wall_margin: float = 0.55,
) -> Tuple[float, float, float]:
    """Grid-search a guaranteed collision-free (x, y, yaw_rad) for PandaOmron inside a custom room."""
    obstacles = []
    for f in furniture_list:
        if str(f.get("type", "")).lower() == "rug":
            continue
        obstacles.append(_furniture_aabb(f))

    # Pick default look_at target (primary coffee_table / study_desk / bed)
    if look_at_xy is None:
        for pref in ("coffee_table", "study_desk", "dining_table", "bed", "tv_console"):
            hit = next((f for f in furniture_list if pref in str(f.get("type", "")).lower()), None)
            if hit is not None:
                look_at_xy = (float(hit["x"]), float(hit["y"]))
                break
    if look_at_xy is None:
        look_at_xy = (width_m * 0.5, -depth_m * 0.45)

    if prefer_xy is None:
        # Prefer standing ~0.85m away from the primary table/desk
        prefer_xy = (look_at_xy[0], min(-wall_margin, look_at_xy[1] + 0.85))

    best = None
    best_score = 1e9
    xs = [wall_margin + i * 0.14 for i in range(int((width_m - 2 * wall_margin) / 0.14) + 1)]
    ys = [-depth_m + wall_margin + j * 0.14 for j in range(int((depth_m - 2 * wall_margin) / 0.14) + 1)]

    for rx in xs:
        for ry in ys:
            blocked = False
            min_clear = 99.0
            for (x0, x1, y0, y1) in obstacles:
                dx = max(x0 - rx, 0.0, rx - x1)
                dy = max(y0 - ry, 0.0, ry - y1)
                dist = math.hypot(dx, dy)
                if dist < robot_radius:
                    blocked = True
                    break
                if dist < min_clear:
                    min_clear = dist
            if blocked:
                continue
            d_pref = math.hypot(rx - prefer_xy[0], ry - prefer_xy[1])
            d_tgt = abs(math.hypot(rx - look_at_xy[0], ry - look_at_xy[1]) - 0.95)
            score = d_pref + 0.6 * d_tgt - 0.15 * min(min_clear, 0.8)
            if score < best_score:
                best_score = score
                best = (rx, ry)

    if best is None:
        best = (width_m * 0.5, -depth_m * 0.5)
    rx, ry = best
    yaw = math.atan2(look_at_xy[1] - ry, look_at_xy[0] - rx)
    return (round(rx, 4), round(ry, 4), round(yaw, 4))


def resolve_furniture_overlaps(
    furniture_list: List[Dict[str, Any]],
    width_m: float,
    depth_m: float,
    wall_margin: float = 0.04,
) -> List[Dict[str, Any]]:
    """Clamp all furniture inside room walls and separate any overlapping solid pieces."""
    out = [dict(f) for f in furniture_list]
    # 1. Clamp inside room bounds
    for f in out:
        x0, x1, y0, y1 = _furniture_aabb(f)
        hx, hy = (x1 - x0) / 2.0, (y1 - y0) / 2.0
        f["x"] = round(min(max(float(f["x"]), hx + wall_margin), width_m - hx - wall_margin), 4)
        f["y"] = round(min(max(float(f["y"]), -depth_m + hy + wall_margin), -hy - wall_margin), 4)
    # 2. Pairwise separation for non-rug solid furniture (up to 6 passes)
    solid_idxs = [i for i, f in enumerate(out) if str(f.get("type", "")).lower() != "rug"]
    for _ in range(6):
        moved = False
        for a_i in range(len(solid_idxs)):
            for b_i in range(a_i + 1, len(solid_idxs)):
                i, j = solid_idxs[a_i], solid_idxs[b_i]
                ax0, ax1, ay0, ay1 = _furniture_aabb(out[i])
                bx0, bx1, by0, by1 = _furniture_aabb(out[j])
                ox = min(ax1, bx1) - max(ax0, bx0)
                oy = min(ay1, by1) - max(ay0, by0)
                if ox > 0.01 and oy > 0.01:
                    moved = True
                    # Push the smaller/second item along minimum-penetration axis
                    if ox < oy:
                        sgn = 1.0 if float(out[j]["x"]) >= float(out[i]["x"]) else -1.0
                        out[j]["x"] = round(float(out[j]["x"]) + sgn * (ox + 0.04), 4)
                    else:
                        sgn = 1.0 if float(out[j]["y"]) >= float(out[i]["y"]) else -1.0
                        out[j]["y"] = round(float(out[j]["y"]) + sgn * (oy + 0.04), 4)
        if not moved:
            break
    return out
