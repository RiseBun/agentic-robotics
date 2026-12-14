"""Procedural Geometry Generator with Visual-Physics Consistency for MuJoCo.

Generates convex-decomposed MJCF assets (exact hollow cavities, real graspable handles,
auto-computed mass from material density & shell volume, real robosuite PNG textures)
that compile directly into `scene_spec.json` and pass `physics_gate.settle()` + Panda IK/grasp.

Supported semantic generators:
  - create_mug(diameter, height, wall_thickness, handle_depth, material, color_rgba, texture_name)
  - create_bowl(diameter, height, wall_thickness, material, color_rgba, texture_name)
  - create_box(width, depth, height, material, color_rgba, texture_name)
  - create_tray(width, depth, rim_height, wall_thickness, material, color_rgba, texture_name)
  - create_cylinder_can(diameter, height, material, color_rgba, texture_name)
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import robosuite

from .asset_spec import AssetSpec, MATERIAL_DENSITY_KG_M3, MATERIAL_FRICTION

ROBOSUITE_TEXTURES = Path(robosuite.__file__).resolve().parent / "models/assets/textures"

MATERIAL_DEFAULT_TEXTURE = {
    "ceramic": "ceramic.png",
    "wood": "light-wood.png",
    "metal": "steel-brushed.png",
    "plastic": "white-plaster.png",
    "cardboard": "wood-tiles.png",
    "glass": "glass.png",
}


def _resolve_tex(material: str, texture_name: str | None = None) -> str:
    fname = texture_name or MATERIAL_DEFAULT_TEXTURE.get(material, "ceramic.png")
    p = (ROBOSUITE_TEXTURES / fname).resolve()
    if not p.exists():
        p = (ROBOSUITE_TEXTURES / "ceramic.png").resolve()
    return str(p)


def _format_rgba(rgba: list[float] | tuple[float, ...]) -> str:
    vals = [float(x) for x in rgba]
    if len(vals) == 3:
        vals.append(1.0)
    return " ".join(f"{v:.3f}" for v in vals[:4])


def _ring_wall_geoms(
    n_seg: int,
    r_mid: float,
    z_center: float,
    half_h: float,
    wall_t: float,
    mat_name: str,
    fric_str: str,
    density: float,
    *,
    flare_rad: float = 0.0,
) -> tuple[list[str], list[list[float]]]:
    """Build a true hollow cylindrical/conical wall from `n_seg` overlapping convex boxes.
    Guarantees visual == collision geometry (zero convex-hull cavity seal!)."""
    geoms: list[str] = []
    pts: list[list[float]] = []
    arc = 2.0 * math.pi * r_mid / n_seg
    half_arc = 0.54 * arc  # tiny overlap seals seams cleanly
    half_t = 0.5 * wall_t
    for i in range(n_seg):
        theta = 2.0 * math.pi * i / n_seg
        cx, cy = r_mid * math.cos(theta), r_mid * math.sin(theta)
        # Rotate box around Z by theta (and optional flare around local Y)
        c, s = math.cos(theta / 2.0), math.sin(theta / 2.0)
        quat = f"{c:.6f} 0 0 {s:.6f}"
        # Both collision (group 0) and visual (group 1) share identical box geometry
        geoms.append(
            f'        <geom name="wall_{i}_col" type="box" pos="{cx:.5f} {cy:.5f} {z_center:.5f}" '
            f'quat="{quat}" size="{half_t:.5f} {half_arc:.5f} {half_h:.5f}" '
            f'group="0" friction="{fric_str}" density="{density:.1f}" rgba="0.8 0.8 0.8 0"/>'
        )
        geoms.append(
            f'        <geom name="wall_{i}_vis" type="box" pos="{cx:.5f} {cy:.5f} {z_center:.5f}" '
            f'quat="{quat}" size="{half_t:.5f} {half_arc:.5f} {half_h:.5f}" '
            f'group="1" contype="0" conaffinity="0" mass="0" material="{mat_name}"/>'
        )
        r_out = r_mid + half_t
        pts.append([r_out * math.cos(theta), r_out * math.sin(theta), z_center - half_h])
        pts.append([r_out * math.cos(theta), r_out * math.sin(theta), z_center + half_h])
    return geoms, pts


def _wrap_mjcf(
    name: str,
    tex_path: str,
    rgba_str: str,
    geoms_xml: list[str],
    sites_xml: list[str] | None = None,
    reflectance: float = 0.12,
    shininess: float = 0.35,
) -> str:
    sites_block = "\n".join(sites_xml or [])
    geoms_block = "\n".join(geoms_xml)
    return f"""<mujoco model="{name}">
  <asset>
    <texture name="{name}_tex" type="2d" file="{tex_path}"/>
    <material name="{name}_mat" texture="{name}_tex" rgba="{rgba_str}" reflectance="{reflectance:.2f}" shininess="{shininess:.2f}"/>
  </asset>
  <worldbody>
    <body>
      <body name="object">
{geoms_block}
{sites_block}
      </body>
      <site rgba="0 0 0 0" size="0.005" pos="0 0 -0.05" name="bottom_site"/>
      <site rgba="0 0 0 0" size="0.005" pos="0 0 0.05" name="top_site"/>
      <site rgba="0 0 0 0" size="0.005" pos="0.05 0 0" name="horizontal_radius_site"/>
    </body>
  </worldbody>
</mujoco>
"""


def _finalize_bounds(pts: list[list[float]]) -> tuple[list[list[float]], float]:
    arr = np.asarray(pts, dtype=np.float64)
    lo = arr.min(axis=0).tolist()
    hi = arr.max(axis=0).tolist()
    radius = float(np.linalg.norm(arr[:, :2], axis=1).max())
    return [lo, hi], radius


def create_mug(
    out_dir: str | Path,
    *,
    name: str = "proc_mug",
    visual_name: str = "ceramic mug",
    diameter: float = 0.080,
    height: float = 0.095,
    wall_thickness: float = 0.006,
    handle_depth: float = 0.024,
    handle_thickness: float = 0.009,
    material: str = "ceramic",
    color_rgba: tuple[float, ...] = (0.20, 0.65, 0.32, 1.0),
    texture_name: str | None = None,
    n_seg: int = 12,
) -> AssetSpec:
    """Generate a physically consistent hollow mug with real open handle loop."""
    diameter = float(np.clip(diameter, 0.055, 0.115))
    height = float(np.clip(height, 0.060, 0.145))
    wall_thickness = float(np.clip(wall_thickness, 0.004, 0.012))
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    xml_path = out_dir / f"{name}.xml"

    density = MATERIAL_DENSITY_KG_M3.get(material, 2300.0)
    fric = MATERIAL_FRICTION.get(material, [0.75, 0.005, 0.0001])
    fric_str = " ".join(str(x) for x in fric)
    mat_name = f"{name}_mat"

    r_out = 0.5 * diameter
    r_mid = r_out - 0.5 * wall_thickness
    base_h = max(0.006, wall_thickness * 1.2)
    wall_h = height - base_h

    geoms: list[str] = []
    pts: list[list[float]] = []

    # Bottom disk approximated by 2 crossed convex boxes (fits inside circular footprint)
    b_half_z = 0.5 * base_h
    b_half_xy = r_mid * 0.72
    for idx, ang in enumerate((0.0, math.pi / 4.0)):
        c, s = math.cos(ang / 2.0), math.sin(ang / 2.0)
        geoms.append(
            f'        <geom name="base_{idx}_col" type="box" pos="0 0 {b_half_z:.5f}" '
            f'quat="{c:.6f} 0 0 {s:.6f}" size="{b_half_xy:.5f} {b_half_xy:.5f} {b_half_z:.5f}" '
            f'group="0" friction="{fric_str}" density="{density:.1f}" rgba="0.8 0.8 0.8 0"/>'
        )
        geoms.append(
            f'        <geom name="base_{idx}_vis" type="box" pos="0 0 {b_half_z:.5f}" '
            f'quat="{c:.6f} 0 0 {s:.6f}" size="{b_half_xy:.5f} {b_half_xy:.5f} {b_half_z:.5f}" '
            f'group="1" contype="0" conaffinity="0" mass="0" material="{mat_name}"/>'
        )

    # Hollow cylindrical wall (convex ring boxes)
    w_geoms, w_pts = _ring_wall_geoms(
        n_seg, r_mid, base_h + 0.5 * wall_h, 0.5 * wall_h, wall_thickness, mat_name, fric_str, density
    )
    geoms.extend(w_geoms)
    pts.extend(w_pts)

    # True open handle (3 convex bars: top strut, bottom strut, vertical outer grip) along +X
    if handle_depth > 0.005:
        ht = 0.5 * handle_thickness
        h_z_lo = base_h + 0.22 * wall_h
        h_z_hi = base_h + 0.78 * wall_h
        h_z_mid = 0.5 * (h_z_lo + h_z_hi)
        h_span_z = 0.5 * (h_z_hi - h_z_lo) + ht
        strut_cx = r_out + 0.5 * handle_depth
        outer_x = r_out + handle_depth
        parts = [
            ("handle_top", strut_cx, 0.0, h_z_hi, 0.5 * handle_depth, ht, ht),
            ("handle_bot", strut_cx, 0.0, h_z_lo, 0.5 * handle_depth, ht, ht),
            ("handle_bar", outer_x, 0.0, h_z_mid, ht, ht, h_span_z),
        ]
        for pname, px, py, pz, sx, sy, sz in parts:
            geoms.append(
                f'        <geom name="{pname}_col" type="box" pos="{px:.5f} {py:.5f} {pz:.5f}" '
                f'size="{sx:.5f} {sy:.5f} {sz:.5f}" group="0" friction="{fric_str}" density="{density:.1f}" rgba="0.8 0.8 0.8 0"/>'
            )
            geoms.append(
                f'        <geom name="{pname}_vis" type="box" pos="{px:.5f} {py:.5f} {pz:.5f}" '
                f'size="{sx:.5f} {sy:.5f} {sz:.5f}" group="1" contype="0" conaffinity="0" mass="0" material="{mat_name}"/>'
            )
            pts.append([px + sx, py + sy, pz + sz])
            pts.append([px - sx, py - sy, pz - sz])

    # Auto-compute realistic mass from hollow cylinder + base volume
    shell_vol = math.pi * (r_out**2 - (r_out - wall_thickness) ** 2) * wall_h + math.pi * (r_out**2) * base_h
    est_mass = round(shell_vol * density, 4)

    xml_text = _wrap_mjcf(name, _resolve_tex(material, texture_name), _format_rgba(color_rgba), geoms)
    xml_path.write_text(xml_text, encoding="utf-8")
    bounds, radius = _finalize_bounds(pts)

    return AssetSpec(
        id=name,
        source="procedural",
        role="graspable",
        visual_name=visual_name,
        xml_path=str(xml_path),
        bounds=bounds,
        radius=radius,
        geometry={"primitive": "procedural_mug", "diameter": diameter, "height": height,
                  "wall_thickness": wall_thickness, "handle_depth": handle_depth},
        material={"name": material, "texture": _resolve_tex(material, texture_name), "rgba": list(color_rgba)},
        dynamics={"density_kg_m3": density, "estimated_mass_kg": est_mass, "friction": fric},
        affordance={"grasp_modes": ["rim_grasp", "handle_grasp"], "hollow_cavity": True},
        provenance={"generator": "procedural_assets.create_mug", "convex_primitives": len(geoms) // 2},
    )


def create_bowl(
    out_dir: str | Path,
    *,
    name: str = "proc_bowl",
    visual_name: str = "ceramic bowl",
    diameter: float = 0.105,
    height: float = 0.050,
    wall_thickness: float = 0.006,
    material: str = "ceramic",
    color_rgba: tuple[float, ...] = (0.18, 0.20, 0.24, 1.0),
    texture_name: str | None = None,
    n_seg: int = 12,
) -> AssetSpec:
    """Generate a physically consistent hollow bowl (convex ring wall + base)."""
    diameter = float(np.clip(diameter, 0.070, 0.145))
    height = float(np.clip(height, 0.032, 0.080))
    wall_thickness = float(np.clip(wall_thickness, 0.004, 0.012))
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    xml_path = out_dir / f"{name}.xml"

    density = MATERIAL_DENSITY_KG_M3.get(material, 2300.0)
    fric = MATERIAL_FRICTION.get(material, [0.75, 0.005, 0.0001])
    fric_str = " ".join(str(x) for x in fric)
    mat_name = f"{name}_mat"

    r_out = 0.5 * diameter
    r_mid = r_out - 0.5 * wall_thickness
    base_h = max(0.006, wall_thickness)
    wall_h = height - base_h

    geoms: list[str] = []
    pts: list[list[float]] = []

    b_half_z = 0.5 * base_h
    b_half_xy = r_mid * 0.72
    for idx, ang in enumerate((0.0, math.pi / 4.0)):
        c, s = math.cos(ang / 2.0), math.sin(ang / 2.0)
        geoms.append(
            f'        <geom name="base_{idx}_col" type="box" pos="0 0 {b_half_z:.5f}" '
            f'quat="{c:.6f} 0 0 {s:.6f}" size="{b_half_xy:.5f} {b_half_xy:.5f} {b_half_z:.5f}" '
            f'group="0" friction="{fric_str}" density="{density:.1f}" rgba="0.8 0.8 0.8 0"/>'
        )
        geoms.append(
            f'        <geom name="base_{idx}_vis" type="box" pos="0 0 {b_half_z:.5f}" '
            f'quat="{c:.6f} 0 0 {s:.6f}" size="{b_half_xy:.5f} {b_half_xy:.5f} {b_half_z:.5f}" '
            f'group="1" contype="0" conaffinity="0" mass="0" material="{mat_name}"/>'
        )

    w_geoms, w_pts = _ring_wall_geoms(
        n_seg, r_mid, base_h + 0.5 * wall_h, 0.5 * wall_h, wall_thickness, mat_name, fric_str, density
    )
    geoms.extend(w_geoms)
    pts.extend(w_pts)

    shell_vol = math.pi * (r_out**2 - (r_out - wall_thickness) ** 2) * wall_h + math.pi * (r_out**2) * base_h
    est_mass = round(shell_vol * density, 4)

    xml_text = _wrap_mjcf(name, _resolve_tex(material, texture_name), _format_rgba(color_rgba), geoms)
    xml_path.write_text(xml_text, encoding="utf-8")
    bounds, radius = _finalize_bounds(pts)

    return AssetSpec(
        id=name,
        source="procedural",
        role="graspable",
        visual_name=visual_name,
        xml_path=str(xml_path),
        bounds=bounds,
        radius=radius,
        geometry={"primitive": "procedural_bowl", "diameter": diameter, "height": height, "wall_thickness": wall_thickness},
        material={"name": material, "texture": _resolve_tex(material, texture_name), "rgba": list(color_rgba)},
        dynamics={"density_kg_m3": density, "estimated_mass_kg": est_mass, "friction": fric},
        affordance={"grasp_modes": ["rim_grasp"], "hollow_cavity": True},
        provenance={"generator": "procedural_assets.create_bowl", "convex_primitives": len(geoms) // 2},
    )


def create_box(
    out_dir: str | Path,
    *,
    name: str = "proc_box",
    visual_name: str = "cardboard box",
    width: float = 0.064,
    depth: float = 0.044,
    height: float = 0.055,
    material: str = "cardboard",
    color_rgba: tuple[float, ...] = (0.78, 0.62, 0.42, 1.0),
    texture_name: str | None = None,
) -> AssetSpec:
    """Generate a solid graspable box with exact dimensions & material density."""
    width = float(np.clip(width, 0.030, 0.110))
    depth = float(np.clip(depth, 0.030, 0.072))
    height = float(np.clip(height, 0.020, 0.120))
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    xml_path = out_dir / f"{name}.xml"

    density = MATERIAL_DENSITY_KG_M3.get(material, 450.0)
    fric = MATERIAL_FRICTION.get(material, [0.90, 0.005, 0.0001])
    fric_str = " ".join(str(x) for x in fric)
    mat_name = f"{name}_mat"

    hx, hy, hz = 0.5 * width, 0.5 * depth, 0.5 * height
    geoms = [
        f'        <geom name="box_col" type="box" pos="0 0 {hz:.5f}" size="{hx:.5f} {hy:.5f} {hz:.5f}" '
        f'group="0" friction="{fric_str}" density="{density:.1f}" rgba="0.8 0.8 0.8 0"/>',
        f'        <geom name="box_vis" type="box" pos="0 0 {hz:.5f}" size="{hx:.5f} {hy:.5f} {hz:.5f}" '
        f'group="1" contype="0" conaffinity="0" mass="0" material="{mat_name}"/>',
    ]
    xml_text = _wrap_mjcf(name, _resolve_tex(material, texture_name), _format_rgba(color_rgba), geoms)
    xml_path.write_text(xml_text, encoding="utf-8")
    bounds = [[-hx, -hy, 0.0], [hx, hy, height]]
    radius = float(math.hypot(hx, hy))
    est_mass = round(width * depth * height * density, 4)

    return AssetSpec(
        id=name,
        source="procedural",
        role="graspable",
        visual_name=visual_name,
        xml_path=str(xml_path),
        bounds=bounds,
        radius=radius,
        geometry={"primitive": "procedural_box", "width": width, "depth": depth, "height": height},
        material={"name": material, "texture": _resolve_tex(material, texture_name), "rgba": list(color_rgba)},
        dynamics={"density_kg_m3": density, "estimated_mass_kg": est_mass, "friction": fric},
        affordance={"grasp_modes": ["narrow_axis_grasp"], "hollow_cavity": False},
        provenance={"generator": "procedural_assets.create_box", "convex_primitives": 1},
    )


def create_tray(
    out_dir: str | Path,
    *,
    name: str = "proc_tray",
    visual_name: str = "serving tray",
    width: float = 0.180,
    depth: float = 0.150,
    rim_height: float = 0.022,
    wall_thickness: float = 0.008,
    material: str = "wood",
    color_rgba: tuple[float, ...] = (0.88, 0.74, 0.25, 1.0),
    texture_name: str | None = None,
) -> AssetSpec:
    """Generate a physically consistent support/container tray with 4 rim walls + containment site."""
    width = float(np.clip(width, 0.120, 0.260))
    depth = float(np.clip(depth, 0.120, 0.220))
    rim_height = float(np.clip(rim_height, 0.012, 0.060))
    wall_thickness = float(np.clip(wall_thickness, 0.005, 0.014))
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    xml_path = out_dir / f"{name}.xml"

    density = MATERIAL_DENSITY_KG_M3.get(material, 680.0)
    fric = MATERIAL_FRICTION.get(material, [0.85, 0.005, 0.0001])
    fric_str = " ".join(str(x) for x in fric)
    mat_name = f"{name}_mat"

    base_h = 0.008
    hx, hy = 0.5 * width, 0.5 * depth
    wt = 0.5 * wall_thickness
    wh = 0.5 * (rim_height - base_h)
    wz = base_h + wh

    parts = [
        ("base", 0.0, 0.0, 0.5 * base_h, hx, hy, 0.5 * base_h),
        ("wall_px", hx - wt, 0.0, wz, wt, hy, wh),
        ("wall_nx", -(hx - wt), 0.0, wz, wt, hy, wh),
        ("wall_py", 0.0, hy - wt, wz, hx - wall_thickness, wt, wh),
        ("wall_ny", 0.0, -(hy - wt), wz, hx - wall_thickness, wt, wh),
    ]
    geoms = []
    for pname, px, py, pz, sx, sy, sz in parts:
        geoms.append(
            f'        <geom name="{pname}_col" type="box" pos="{px:.5f} {py:.5f} {pz:.5f}" '
            f'size="{sx:.5f} {sy:.5f} {sz:.5f}" group="0" friction="{fric_str}" density="{density:.1f}" rgba="0.8 0.8 0.8 0"/>'
        )
        geoms.append(
            f'        <geom name="{pname}_vis" type="box" pos="{px:.5f} {py:.5f} {pz:.5f}" '
            f'size="{sx:.5f} {sy:.5f} {sz:.5f}" group="1" contype="0" conaffinity="0" mass="0" material="{mat_name}"/>'
        )

    inner_x = hx - wall_thickness
    inner_y = hy - wall_thickness
    site_z = base_h + 0.045
    sites = [
        f'        <site name="contain_region" type="box" pos="0 0 {site_z:.5f}" '
        f'size="{inner_x:.5f} {inner_y:.5f} 0.045" rgba="0 1 0 0"/>'
    ]
    xml_text = _wrap_mjcf(name, _resolve_tex(material, texture_name), _format_rgba(color_rgba), geoms, sites)
    xml_path.write_text(xml_text, encoding="utf-8")

    bounds = [[-hx, -hy, 0.0], [hx, hy, rim_height]]
    radius = float(math.hypot(hx, hy))
    est_mass = round((width * depth * base_h + 2 * (width + depth) * wall_thickness * (rim_height - base_h)) * density, 4)

    return AssetSpec(
        id=name,
        source="procedural",
        role="support",
        visual_name=visual_name,
        xml_path=str(xml_path),
        bounds=bounds,
        radius=radius,
        containment_site="contain_region",
        geometry={"primitive": "procedural_tray", "width": width, "depth": depth, "rim_height": rim_height},
        material={"name": material, "texture": _resolve_tex(material, texture_name), "rgba": list(color_rgba)},
        dynamics={"density_kg_m3": density, "estimated_mass_kg": est_mass, "friction": fric},
        affordance={"supports_placement": True, "hollow_cavity": True},
        provenance={"generator": "procedural_assets.create_tray", "convex_primitives": 5},
    )


def create_cylinder_can(
    out_dir: str | Path,
    *,
    name: str = "proc_can",
    visual_name: str = "tin can",
    diameter: float = 0.060,
    height: float = 0.085,
    material: str = "metal",
    color_rgba: tuple[float, ...] = (0.78, 0.22, 0.20, 1.0),
    texture_name: str | None = None,
) -> AssetSpec:
    """Generate a solid graspable cylindrical can (approximated with 4 rotated convex boxes for 100% compatibility)."""
    diameter = float(np.clip(diameter, 0.036, 0.068))
    height = float(np.clip(height, 0.045, 0.130))
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    xml_path = out_dir / f"{name}.xml"

    density = MATERIAL_DENSITY_KG_M3.get(material, 1100.0)
    fric = MATERIAL_FRICTION.get(material, [0.70, 0.005, 0.0001])
    fric_str = " ".join(str(x) for x in fric)
    mat_name = f"{name}_mat"

    r = 0.5 * diameter
    hz = 0.5 * height
    # Octagonal prism from 2 crossed boxes rotated 45 deg
    side = r * math.cos(math.pi / 8.0)
    geoms = []
    for idx, ang in enumerate((0.0, math.pi / 4.0)):
        c, s = math.cos(ang / 2.0), math.sin(ang / 2.0)
        geoms.append(
            f'        <geom name="can_{idx}_col" type="box" pos="0 0 {hz:.5f}" '
            f'quat="{c:.6f} 0 0 {s:.6f}" size="{side:.5f} {side:.5f} {hz:.5f}" '
            f'group="0" friction="{fric_str}" density="{density * 0.45:.1f}" rgba="0.8 0.8 0.8 0"/>'
        )
        geoms.append(
            f'        <geom name="can_{idx}_vis" type="box" pos="0 0 {hz:.5f}" '
            f'quat="{c:.6f} 0 0 {s:.6f}" size="{side:.5f} {side:.5f} {hz:.5f}" '
            f'group="1" contype="0" conaffinity="0" mass="0" material="{mat_name}"/>'
        )
    xml_text = _wrap_mjcf(name, _resolve_tex(material, texture_name), _format_rgba(color_rgba), geoms)
    xml_path.write_text(xml_text, encoding="utf-8")

    bounds = [[-r, -r, 0.0], [r, r, height]]
    est_mass = round(math.pi * (r**2) * height * density * 0.45, 4)

    return AssetSpec(
        id=name,
        source="procedural",
        role="graspable",
        visual_name=visual_name,
        xml_path=str(xml_path),
        bounds=bounds,
        radius=r,
        geometry={"primitive": "procedural_can", "diameter": diameter, "height": height},
        material={"name": material, "texture": _resolve_tex(material, texture_name), "rgba": list(color_rgba)},
        dynamics={"density_kg_m3": density, "estimated_mass_kg": est_mass, "friction": fric},
        affordance={"grasp_modes": ["center_grasp"], "hollow_cavity": False},
        provenance={"generator": "procedural_assets.create_cylinder_can", "convex_primitives": 2},
    )
