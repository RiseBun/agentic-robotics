"""Decoupled Blender Headless Modeling Bridge (P0-3).

Supports two clean execution modes (zero Blender C++ kernel modification):
  1. Local Headless Blender (`blender --background --python ...`) when Blender is installed
     (e.g. on the x86-64 RTX 4090 modeling node).
  2. Lightweight pure-Python `trimesh` fallback on ARM64 Thor when Blender is absent,
     exposing the EXACT same atomic modeling tool interface (`create_revolved_asset`)
     and exporting standard `AssetSpec` + MuJoCo MJCF!
"""
from __future__ import annotations

import json
import math
import shutil
import re
import os
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import trimesh

from .asset_spec import AssetSpec, MATERIAL_DENSITY_KG_M3, MATERIAL_FRICTION
from .procedural_assets import _format_rgba, _resolve_tex


def has_blender() -> bool:
    return shutil.which("blender") is not None


def generate_blender_bpy_script(recipe: dict[str, Any], out_obj: Path) -> str:
    """Emit a self-contained headless Blender `bpy` script for x86-64 RTX 4090 execution."""
    return f"""import bpy, bmesh, math
bpy.ops.wm.read_factory_settings(use_empty=True)
profile = {json.dumps(recipe["profile_rz_m"])}
segs = {int(recipe.get("segments", 24))}
mesh = bpy.data.meshes.new("{recipe['name']}")
obj = bpy.data.objects.new("{recipe['name']}", mesh)
bpy.context.collection.objects.link(obj)
bm = bmesh.new()
verts = [bm.verts.new((r, 0.0, z)) for r, z in profile]
for i in range(len(verts) - 1):
    bm.edges.new((verts[i], verts[i + 1]))
bmesh.ops.spin(bm, geom=list(bm.verts) + list(bm.edges), cent=(0, 0, 0), axis=(0, 0, 1), angle=2 * math.pi, steps=segs, use_merge=True)
bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
bm.to_mesh(mesh)
bm.free()
bpy.ops.wm.obj_export(filepath={json.dumps(str(out_obj))}, export_selected_objects=False)
"""


def create_revolved_asset(
    out_dir: str | Path,
    *,
    name: str = "revolved_pot",
    visual_name: str = "blue ceramic pot",
    profile_rz_mm: list[list[float]] = ((0, 0), (42, 0), (48, 35), (44, 75), (38, 75), (42, 35), (36, 8), (0, 8)),
    material: str = "ceramic",
    color_rgba: tuple[float, ...] = (0.18, 0.42, 0.78, 1.0),
    segments: int = 24,
    prefer_blender: bool = True,
) -> AssetSpec:
    """Create a custom 3D revolved object (pot, kettle, vase, flared cup) via Blender headless
    (on x86-64 4090) or trimesh fallback (on Thor), outputting a MuJoCo-ready AssetSpec + MJCF."""
    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    profile_rz_m = [[float(r) / 1000.0, float(z) / 1000.0] for r, z in profile_rz_mm]
    obj_path = out / f"{name}.obj"
    recipe_path = out / f"{name}_blender_recipe.json"
    recipe = {"name": name, "profile_rz_m": profile_rz_m, "segments": segments, "material": material}
    recipe_path.write_text(json.dumps(recipe, indent=2), encoding="utf-8")

    backend_used = "trimesh_fallback"
    if prefer_blender and has_blender():
        script_path = out / f"{name}_build.py"
        script_path.write_text(generate_blender_bpy_script(recipe, obj_path), encoding="utf-8")
        subprocess.run(["blender", "--background", "--python", str(script_path)], check=True, stdout=subprocess.DEVNULL)
        backend_used = "blender_headless"
    else:
        # Pure-Python trimesh lathe (identical geometry, zero ARM64 dependency!)
        pts = np.asarray(profile_rz_m, dtype=np.float64)
        mesh = trimesh.creation.revolve(pts, sections=segments)
        mesh.export(str(obj_path))

    loaded = trimesh.load(str(obj_path), force="mesh")
    lo, hi = loaded.bounds[0].tolist(), loaded.bounds[1].tolist()
    radius = float(np.linalg.norm(loaded.vertices[:, :2], axis=1).max())
    density = MATERIAL_DENSITY_KG_M3.get(material, 2300.0)
    fric = MATERIAL_FRICTION.get(material, [0.75, 0.005, 0.0001])
    fric_str = " ".join(str(x) for x in fric)
    tex_path = _resolve_tex(material)
    rgba_str = _format_rgba(color_rgba)

    xml_path = out / f"{name}.xml"
    xml_path.write_text(
        f"""<mujoco model="{name}">
  <asset>
    <mesh name="{name}_mesh" file="{obj_path}" scale="1 1 1"/>
    <texture name="{name}_tex" type="2d" file="{tex_path}"/>
    <material name="{name}_mat" texture="{name}_tex" rgba="{rgba_str}" reflectance="0.12" shininess="0.35"/>
  </asset>
  <worldbody>
    <body>
      <body name="object">
        <geom name="{name}_col" type="cylinder" pos="0 0 {(hi[2]-lo[2])/2:.5f}" size="{radius*0.92:.5f} {(hi[2]-lo[2])/2:.5f}" group="0" friction="{fric_str}" density="{density * 0.35:.1f}" rgba="0.8 0.8 0.8 0"/>
        <geom name="{name}_vis" type="mesh" mesh="{name}_mesh" group="1" contype="0" conaffinity="0" mass="0" material="{name}_mat"/>
      </body>
    </body>
  </worldbody>
</mujoco>
""",
        encoding="utf-8",
    )

    return AssetSpec(
        id=name,
        source="procedural",
        role="graspable",
        visual_name=visual_name,
        xml_path=str(xml_path),
        bounds=[lo, hi],
        radius=radius,
        geometry={"primitive": "revolved_mesh", "profile_rz_mm": profile_rz_mm, "segments": segments},
        material={"name": material, "texture": tex_path, "rgba": list(color_rgba)},
        dynamics={"density_kg_m3": density, "estimated_mass_kg": round(max(0.05, abs(float(loaded.volume)) * density * 0.35), 4), "friction": fric},
        affordance={"grasp_modes": ["rim_grasp"], "hollow_cavity": True},
        provenance={"generator": "blender_bridge.create_revolved_asset", "backend": backend_used, "recipe": str(recipe_path)},
    )


DEFAULT_MATPOOL_HOST = "matpool"
DEFAULT_MATPOOL_BLENDER_DIR = "/root/eua-blender"
DEFAULT_MATPOOL_PYTHON = "/root/miniconda3/bin/python3"
DEFAULT_QZ_HOST = "qz-host"
DEFAULT_4090_JOB_ID = "job-a1fbb3ee-a86a-4b3c-8c29-27c862917c61"
DEFAULT_4090_BLENDER_DIR = "/inspire/hdd/project/natural-physical-feedback/rssx26043/eua-blender"



def _build_vessel_collision_geoms(
    recipe: dict[str, Any] | None,
    dims: list[float],
    fric_str: str,
    density: float,
) -> tuple[list[str], dict[str, Any]]:
    """Build true hollow segmented convex collision walls + base + dedicated handle/spout collision boxes
    matching `blender_worker.py` geometry to the millimeter."""
    import math

    geoms: list[str] = []
    meta: dict[str, Any] = {"hollow_cavity": True}

    if recipe and recipe.get("profile_rz_mm"):
        prof = [[float(r) / 1000.0, float(z) / 1000.0] for r, z in recipe["profile_rz_mm"]]
        max_r = max(p[0] for p in prof)
        max_z = max(p[1] for p in prof)
        # Estimate inner floor height from profile points near r == 0 with z > 0
        inner_floor_pts = [p[1] for p in prof if p[0] <= 0.002 and p[1] > 0.001]
        z_floor = min(inner_floor_pts) if inner_floor_pts else max(0.006, max_z * 0.10)
        z_floor = min(max(z_floor, 0.005), max_z * 0.25)

        # Estimate base radius and wall thickness from profile
        base_pts = [p[0] for p in prof if p[1] <= 0.002 and p[0] > 0.005]
        base_r = max(base_pts) if base_pts else max_r * 0.85
        # Split profile into outer (ascending z) and inner (descending z) if closed cavity profile
        peak_idx = max(range(len(prof)), key=lambda i: prof[i][1])
        outer_pts = [p for p in prof[: peak_idx + 1] if p[1] >= z_floor * 0.5]
        inner_pts = [p for p in prof[peak_idx:] if p[1] >= z_floor * 0.8 and p[0] > 0.005]
        if outer_pts and inner_pts:
            avg_out = sum(p[0] for p in outer_pts) / len(outer_pts)
            avg_in = sum(p[0] for p in inner_pts) / len(inner_pts)
            wall_t = min(max(avg_out - avg_in, 0.004), 0.012)
            r_mid = 0.5 * (avg_out + avg_in)
        else:
            wall_t = 0.005
            r_mid = max_r - 0.5 * wall_t
    else:
        max_r = 0.5 * min(dims[0], dims[1])
        max_z = dims[2]
        z_floor = max(0.006, max_z * 0.10)
        base_r = max_r * 0.88
        wall_t = 0.005
        r_mid = max_r - 0.5 * wall_t

    # 1) Solid flat base cylinder
    geoms.append(
        f'        <geom name="base_col" type="cylinder" pos="0 0 {0.5 * z_floor:.5f}" '
        f'size="{base_r:.5f} {0.5 * z_floor:.5f}" group="0" friction="{fric_str}" '
        f'density="{density:.1f}" rgba="0.8 0.8 0.8 0"/>'
    )

    # 2) Segmented convex hollow wall (16 segments, 2 vertical bands for curved vessels)
    n_seg = 16
    wall_h = max(0.010, max_z - z_floor)
    half_t = 0.5 * wall_t
    arc = 2.0 * math.pi * r_mid / n_seg
    half_arc = 0.54 * arc
    z_center = z_floor + 0.5 * wall_h
    half_h = 0.5 * wall_h
    for i in range(n_seg):
        theta = 2.0 * math.pi * i / n_seg
        cx, cy = r_mid * math.cos(theta), r_mid * math.sin(theta)
        c, s = math.cos(theta / 2.0), math.sin(theta / 2.0)
        geoms.append(
            f'        <geom name="wall_{i}_col" type="box" pos="{cx:.5f} {cy:.5f} {z_center:.5f}" '
            f'quat="{c:.6f} 0 0 {s:.6f}" size="{half_t:.5f} {half_arc:.5f} {half_h:.5f}" '
            f'group="0" friction="{fric_str}" density="{density:.1f}" rgba="0.8 0.8 0.8 0"/>'
        )

    meta["cavity_floor_z_m"] = round(z_floor, 5)
    meta["cavity_top_z_m"] = round(max_z, 5)
    meta["cavity_inner_radius_m"] = round(max(0.005, r_mid - half_t), 5)

    # 3) Dedicated handle collision boxes (exact match to blender_worker._create_handle_mesh)
    handle_pts: list[list[float]] = []
    hcfg = (recipe or {}).get("handle")
    if hcfg:
        h_depth = float(hcfg.get("depth_mm", 22.0)) / 1000.0
        h_thick = float(hcfg.get("thickness_mm", 9.0)) / 1000.0
        z_lo = float(hcfg.get("z_low_ratio", 0.35)) * max_z
        z_hi = float(hcfg.get("z_high_ratio", 0.78)) * max_z
        ht = 0.5 * h_thick
        embed = 0.005
        sides = [("pos", 1.0)]
        if hcfg.get("mirror_dual", False):
            sides.append(("neg", -1.0))
        for tag, sgn in sides:
            x_in = sgn * (max_r - embed)
            x_out = sgn * (max_r + h_depth)
            x_mid = 0.5 * (x_in + x_out)
            span_x = 0.5 * abs(x_out - x_in)
            z_mid = 0.5 * (z_lo + z_hi)
            span_z = 0.5 * abs(z_hi - z_lo) + ht
            for part, cx, cz, sx, sy, sz in [
                ("top", x_mid, z_hi, span_x, ht, ht),
                ("bot", x_mid, z_lo, span_x, ht, ht),
                ("out", x_out, z_mid, ht, ht, span_z),
            ]:
                geoms.append(
                    f'        <geom name="handle_{tag}_{part}_col" type="box" pos="{cx:.5f} 0 {cz:.5f}" '
                    f'size="{sx:.5f} {sy:.5f} {sz:.5f}" group="0" friction="{fric_str}" '
                    f'density="{density:.1f}" rgba="0.8 0.8 0.8 0"/>'
                )
            handle_pts.append([round(x_out, 5), 0.0, round(z_mid, 5)])
    if handle_pts:
        meta["handle_points_local"] = handle_pts

    # 4) Dedicated spout collision box (if present)
    scfg = (recipe or {}).get("spout")
    if scfg:
        rad = math.radians(float(scfg.get("angle_deg", 35.0)))
        length = float(scfg.get("length_mm", 35.0)) / 1000.0
        s_rad = float(scfg.get("radius_mm", 9.0)) / 1000.0
        z_att = float(scfg.get("z_ratio", 0.55)) * max_z
        dx = -(max_r - 0.004 + 0.5 * length * math.cos(rad))
        dz = z_att + 0.5 * length * math.sin(rad)
        rot_y = math.pi / 2.0 - rad
        cy_q, sy_q = math.cos(rot_y / 2.0), math.sin(rot_y / 2.0)
        geoms.append(
            f'        <geom name="spout_col" type="cylinder" pos="{dx:.5f} 0 {dz:.5f}" '
            f'quat="{cy_q:.6f} 0 {sy_q:.6f} 0" size="{s_rad * 0.85:.5f} {0.5 * length:.5f}" '
            f'group="0" friction="{fric_str}" density="{density:.1f}" rgba="0.8 0.8 0.8 0"/>'
        )
        meta["spout_point_local"] = [round(dx, 5), 0.0, round(dz, 5)]

    return geoms, meta


def _build_lid_collision_geoms(
    recipe: dict[str, Any] | None,
    dims: list[float],
    fric_str: str,
    density: float,
) -> tuple[list[str], dict[str, Any]]:
    """Build accurate multi-cylinder collision geoms for lid rim plug, flange disc, and top knob."""
    lcfg = (recipe or {}).get("lid") or {}
    lid_r = float(lcfg.get("radius_mm", 0.5 * min(dims[0], dims[1]) * 1000.0)) / 1000.0
    lid_t = float(lcfg.get("thickness_mm", 6.0)) / 1000.0
    knob_r = float(lcfg.get("knob_radius_mm", 11.0)) / 1000.0
    knob_h = float(lcfg.get("knob_height_mm", 16.0)) / 1000.0

    geoms = [
        f'        <geom name="lid_plug_col" type="cylinder" pos="0 0 {lid_t * 0.30:.5f}" '
        f'size="{lid_r * 0.86:.5f} {lid_t * 0.30:.5f}" group="0" friction="{fric_str}" density="{density:.1f}" rgba="0.8 0.8 0.8 0"/>',
        f'        <geom name="lid_disc_col" type="cylinder" pos="0 0 {lid_t * 1.40:.5f}" '
        f'size="{lid_r * 1.00:.5f} {lid_t * 0.80:.5f}" group="0" friction="{fric_str}" density="{density:.1f}" rgba="0.8 0.8 0.8 0"/>',
        f'        <geom name="knob_stem_col" type="cylinder" pos="0 0 {lid_t * 2.40 + knob_h * 0.30:.5f}" '
        f'size="{knob_r * 0.48:.5f} {knob_h * 0.30:.5f}" group="0" friction="{fric_str}" density="{density:.1f}" rgba="0.8 0.8 0.8 0"/>',
        f'        <geom name="knob_top_col" type="cylinder" pos="0 0 {lid_t * 2.40 + knob_h * 0.80:.5f}" '
        f'size="{knob_r:.5f} {knob_h * 0.22:.5f}" group="0" friction="{fric_str}" density="{density:.1f}" rgba="0.8 0.8 0.8 0"/>',
    ]
    knob_z = lid_t * 2.40 + knob_h * 0.80
    meta = {
        "hollow_cavity": False,
        "knob_point_local": [0.0, 0.0, round(knob_z, 5)],
    }
    return geoms, meta


def compile_blender_bundle_to_assetspecs(
    bundle_dir: str | Path,
    *,
    source: str = "blender",
    name: str,
    visual_name: str,
    material: str = "ceramic",
    color_rgba: tuple[float, ...] = (0.16, 0.42, 0.82, 1.0),
) -> list[AssetSpec]:
    """Convert exported Blender OBJ files (`<name>_body.obj` and optional `<name>_lid.obj`)
    into validated, robosuite-compatible MuJoCo MJCFs and `AssetSpec` objects."""
    out = Path(bundle_dir).resolve()
    manifest = out / f"{name}_manifest.json"
    version = json.loads(manifest.read_text(encoding="utf-8")).get("blender_version") if manifest.exists() else None
    tex_path = _resolve_tex(material)
    density = MATERIAL_DENSITY_KG_M3.get(material, 2300.0)
    fric = MATERIAL_FRICTION.get(material, [0.75, 0.005, 0.0001])
    fric_str = " ".join(str(x) for x in fric)
    rgba_str = _format_rgba(color_rgba)
    specs: list[AssetSpec] = []

    for suffix, role_label, grasp_modes in [
        ("body", visual_name, ["handle_grasp", "rim_grasp"]),
        ("lid", f"{visual_name} lid", ["knob_grasp"]),
    ]:
        obj_p = out / f"{name}_{suffix}.obj"
        if not obj_p.exists():
            continue
        loaded = trimesh.load(str(obj_p), force="mesh")
        lo, hi = loaded.bounds[0].tolist(), loaded.bounds[1].tolist()
        dims = [hi[i] - lo[i] for i in range(3)]
        radius = float(np.linalg.norm(loaded.vertices[:, :2], axis=1).max())
        recipe_data: dict[str, Any] | None = None
        for rpath in (out / "recipe.json", out / f"{name}_manifest.json"):
            if rpath.exists():
                raw = json.loads(rpath.read_text(encoding="utf-8"))
                recipe_data = raw.get("recipe", raw)
                break
        if suffix == "body":
            col_geoms, col_meta = _build_vessel_collision_geoms(recipe_data, dims, fric_str, density)
        else:
            col_geoms, col_meta = _build_lid_collision_geoms(recipe_data, dims, fric_str, density)
        col_block = "\n".join(col_geoms)
        asset_id = name if suffix == "body" else f"{name}_lid"
        xml_p = out / f"{asset_id}.xml"
        xml_p.write_text(
            f"""<mujoco model="{asset_id}">
  <asset>
    <mesh name="{asset_id}_mesh" file="{obj_p}" scale="1 1 1"/>
    <texture name="{asset_id}_tex" type="2d" file="{tex_path}"/>
    <material name="{asset_id}_mat" texture="{asset_id}_tex" rgba="{rgba_str}" reflectance="0.15" shininess="0.40"/>
  </asset>
  <worldbody>
    <body>
      <body name="object">
{col_block}
        <geom name="vis" type="mesh" mesh="{asset_id}_mesh" group="1" contype="0" conaffinity="0" mass="0" material="{asset_id}_mat"/>
      </body>
      <site rgba="0 0 0 0" size="0.005" pos="0 0 -0.05" name="bottom_site"/>
      <site rgba="0 0 0 0" size="0.005" pos="0 0 0.05" name="top_site"/>
      <site rgba="0 0 0 0" size="0.005" pos="0.05 0 0" name="horizontal_radius_site"/>
    </body>
  </worldbody>
</mujoco>
""",
            encoding="utf-8",
        )
        if suffix == "body" and not col_meta.get("handle_points_local"):
            grasp_modes = ["rim_grasp"]
        aff = {"grasp_modes": grasp_modes, **col_meta}
        specs.append(
            AssetSpec(
                id=asset_id,
                source=source,
                role="graspable",
                visual_name=role_label,
                xml_path=str(xml_p),
                bounds=[lo, hi],
                radius=radius,
                kitchen_mesh=True,
                geometry={"primitive": f"blender_{suffix}", "dims_m": [round(x, 4) for x in dims], "collision_geoms": len(col_geoms)},
                material={"name": material, "texture": tex_path, "rgba": list(color_rgba)},
                dynamics={"density_kg_m3": density, "friction": fric},
                affordance=aff,
                provenance={"generator": "blender_worker", "blender_version": version, "obj_path": str(obj_p)},
            )
        )
    return specs


def build_asset_remote_matpool(
    recipe: dict[str, Any],
    out_dir: str | Path,
    *,
    ssh_host: str = DEFAULT_MATPOOL_HOST,
    remote_blender_dir: str = DEFAULT_MATPOOL_BLENDER_DIR,
    remote_python: str = DEFAULT_MATPOOL_PYTHON,
) -> list[AssetSpec]:
    """Dispatch a Blender 5.0 (bpy) modeling recipe directly to the x86-64 Matpool RTX 3090 node
    over passwordless SSH (zero qzcli proxy needed) and compile with segmented hollow collisions."""
    import base64
    import io
    import tarfile

    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    name = recipe["name"]
    if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
        raise ValueError("Use an alphanumeric asset ID with optional _ or -")
    if os.environ.get("EUA_BLENDER_LOCAL") == "1":
        bundle = out / name
        bundle.mkdir(exist_ok=True)
        recipe_path = bundle / "recipe.json"
        recipe_path.write_text(json.dumps(recipe), encoding="utf-8")
        subprocess.run([remote_python, str(Path(remote_blender_dir) / "blender_worker.py"),
                        "--", "--recipe", str(recipe_path), "--out", str(bundle)],
                       check=True, capture_output=True, timeout=120)
    else:
        recipe_b64 = base64.b64encode(json.dumps(recipe).encode("utf-8")).decode("ascii")
        remote_script = (
            f"set -e; BASE={remote_blender_dir}; OUT=$BASE/outputs/{name}; mkdir -p $OUT; "
            f"echo {recipe_b64} | base64 -d > $OUT/recipe.json; "
            f"{remote_python} $BASE/blender_worker.py -- --recipe $OUT/recipe.json --out $OUT >/dev/null; "
            f"tar -czf - -C $BASE/outputs {name}"
        )
        res = subprocess.run(["ssh", "-o", "ServerAliveInterval=30", ssh_host, remote_script], capture_output=True, check=True)
        with tarfile.open(fileobj=io.BytesIO(res.stdout), mode="r:gz") as tf:
            tf.extractall(out)

    rgba = tuple(float(v) for v in recipe.get("color_rgb", [0.16, 0.42, 0.82])[:3]) + (1.0,)
    return compile_blender_bundle_to_assetspecs(
        out / name,
        source="blender_matpool",
        name=name,
        visual_name=recipe.get("visual_name", name.replace("_", " ")),
        material=recipe.get("material", "ceramic"),
        color_rgba=rgba,
    )


def build_asset_remote_4090(
    recipe: dict[str, Any],
    out_dir: str | Path,
    *,
    qz_host: str = DEFAULT_QZ_HOST,
    job_id: str = DEFAULT_4090_JOB_ID,
    remote_blender_dir: str = DEFAULT_4090_BLENDER_DIR,
    prefer_matpool: bool = True,
) -> list[AssetSpec]:
    """Build custom 3D asset on remote x86-64 Blender GPU worker (defaults to direct Matpool RTX 3090)."""
    if prefer_matpool:
        return build_asset_remote_matpool(recipe, out_dir)
    """Dispatch a Blender 4.2 modeling recipe to the remote x86-64 RTX 4090 node via `qzcli worker exec`
    and pull back the generated OBJ bundle (zero reverse tunnel needed)."""
    import base64
    import io
    import tarfile

    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    name = recipe["name"]
    recipe_b64 = base64.b64encode(json.dumps(recipe).encode("utf-8")).decode("ascii")
    remote_script = (
        f"set -e; BASE={remote_blender_dir}; OUT=$BASE/outputs/{name}; mkdir -p $OUT; "
        f"echo {recipe_b64} | base64 -d > $OUT/recipe.json; "
        f"$BASE/blender/blender --background --python $BASE/blender_worker.py -- --recipe $OUT/recipe.json --out $OUT >/dev/null; "
        f"echo BEGIN_B64; tar -czf - -C $BASE/outputs {name} | base64 -w0; echo; echo END_B64"
    )
    remote_b64 = base64.b64encode(remote_script.encode("utf-8")).decode("ascii")
    cmd = f'~/.local/bin/qzcli worker exec {job_id} "echo {remote_b64} | base64 -d | bash"'
    res = subprocess.run(["ssh", "-o", "ServerAliveInterval=30", qz_host, cmd], capture_output=True, text=True, check=True)
    txt = res.stdout.replace("\r", "")
    s = txt.index("BEGIN_B64") + len("BEGIN_B64")
    e = txt.index("END_B64", s)
    tar_bytes = base64.b64decode("".join(txt[s:e].split()))
    with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:gz") as tf:
        tf.extractall(out)

    rgba = tuple(float(v) for v in recipe.get("color_rgb", [0.16, 0.42, 0.82])[:3]) + (1.0,)
    return compile_blender_bundle_to_assetspecs(
        out / name,
        source="blender_4090",
        name=name,
        visual_name=recipe.get("visual_name", name.replace("_", " ")),
        material=recipe.get("material", "ceramic"),
        color_rgba=rgba,
    )
