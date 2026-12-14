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


DEFAULT_QZ_HOST = "qz-host"
DEFAULT_4090_JOB_ID = "job-a1fbb3ee-a86a-4b3c-8c29-27c862917c61"
DEFAULT_4090_BLENDER_DIR = "/inspire/hdd/project/natural-physical-feedback/rssx26043/eua-blender"


def compile_blender_bundle_to_assetspecs(
    bundle_dir: str | Path,
    *,
    name: str,
    visual_name: str,
    material: str = "ceramic",
    color_rgba: tuple[float, ...] = (0.16, 0.42, 0.82, 1.0),
) -> list[AssetSpec]:
    """Convert exported Blender OBJ files (`<name>_body.obj` and optional `<name>_lid.obj`)
    into validated, robosuite-compatible MuJoCo MJCFs and `AssetSpec` objects."""
    out = Path(bundle_dir).resolve()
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
        hx = min(0.5 * dims[0], 0.5 * dims[1]) * 0.90
        hz = 0.5 * dims[2] if suffix == "body" else min(0.010, 0.5 * dims[2])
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
        <geom name="col" type="box" pos="0 0 {hz:.5f}" size="{hx:.5f} {hx:.5f} {hz:.5f}" group="0" friction="{fric_str}" density="{density * 0.38:.1f}" rgba="0.8 0.8 0.8 0"/>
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
        specs.append(
            AssetSpec(
                id=asset_id,
                source="blender_4090",
                role="graspable",
                visual_name=role_label,
                xml_path=str(xml_p),
                bounds=[lo, hi],
                radius=radius,
                kitchen_mesh=True,
                geometry={"primitive": f"blender_{suffix}", "dims_m": [round(x, 4) for x in dims]},
                material={"name": material, "texture": tex_path, "rgba": list(color_rgba)},
                dynamics={"density_kg_m3": density, "friction": fric},
                affordance={"grasp_modes": grasp_modes, "hollow_cavity": True},
                provenance={"generator": "blender_4.2.3_headless_4090", "obj_path": str(obj_p)},
            )
        )
    return specs


def build_asset_remote_4090(
    recipe: dict[str, Any],
    out_dir: str | Path,
    *,
    qz_host: str = DEFAULT_QZ_HOST,
    job_id: str = DEFAULT_4090_JOB_ID,
    remote_blender_dir: str = DEFAULT_4090_BLENDER_DIR,
) -> list[AssetSpec]:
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
        name=name,
        visual_name=recipe.get("visual_name", name.replace("_", " ")),
        material=recipe.get("material", "ceramic"),
        color_rgba=rgba,
    )
