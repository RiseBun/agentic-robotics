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
