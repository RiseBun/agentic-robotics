#!/usr/bin/env python3
"""Headless Blender 4.2 Atomic Modeling Worker (runs on x86-64 RTX 4090 node).

Supports:
  - create_revolved_mesh (pot, kettle, vase, mug, flared bowl)
  - add_handle + duplicate_and_mirror (symmetrical dual handles)
  - add_spout (kettle/pitcher spout)
  - add_lid (separate movable lid with top knob)
  - Automatic `bpy.ops.object.join()` before OBJ export so MuJoCo's single-mesh loader
    renders the COMPLETE joined body (vessel + dual handles + spout) as one clean mesh!
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import bpy
import bmesh
from mathutils import Matrix


def _clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def _create_revolved_mesh(name: str, profile_rz_m: list[list[float]], segments: int = 32):
    mesh = bpy.data.meshes.new(name)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    bm = bmesh.new()
    verts = [bm.verts.new((float(r), 0.0, float(z))) for r, z in profile_rz_m]
    for i in range(len(verts) - 1):
        bm.edges.new((verts[i], verts[i + 1]))
    bmesh.ops.spin(
        bm,
        geom=list(bm.verts) + list(bm.edges),
        cent=(0.0, 0.0, 0.0),
        axis=(0.0, 0.0, 1.0),
        angle=2.0 * math.pi,
        steps=int(segments),
        use_merge=True,
    )
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-5)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(mesh)
    bm.free()
    return obj


def _create_handle_mesh(
    name: str,
    outer_r: float,
    z_low: float,
    z_high: float,
    depth: float,
    thickness: float,
    side_sign: float = 1.0,
):
    """Build a clean U-shaped handle anchored 5mm inside the outer wall."""
    mesh = bpy.data.meshes.new(name)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    bm = bmesh.new()
    ht = 0.5 * thickness
    embed = 0.005
    x_in = side_sign * (outer_r - embed)
    x_out = side_sign * (outer_r + depth)
    x_mid = 0.5 * (x_in + x_out)
    span_x = 0.5 * abs(x_out - x_in)
    z_mid = 0.5 * (z_low + z_high)
    span_z = 0.5 * abs(z_high - z_low) + ht

    for cx, cz, sx, sy, sz in [
        (x_mid, z_high, span_x, ht, ht),
        (x_mid, z_low, span_x, ht, ht),
        (x_out, z_mid, ht, ht, span_z),
    ]:
        mat = Matrix.Translation((cx, 0.0, cz)) @ Matrix.Diagonal((sx * 2, sy * 2, sz * 2, 1.0))
        bmesh.ops.create_cube(bm, size=1.0, matrix=mat)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(mesh)
    bm.free()
    return obj


def _create_spout_mesh(name: str, outer_r: float, z_attach: float, length: float, radius: float, angle_deg: float = 35.0):
    """Build an angled kettle/pitcher spout along -X."""
    mesh = bpy.data.meshes.new(name)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    bm = bmesh.new()
    rad = math.radians(angle_deg)
    dx = -(outer_r - 0.004 + 0.5 * length * math.cos(rad))
    dz = z_attach + 0.5 * length * math.sin(rad)
    rot = Matrix.Rotation(math.pi / 2.0 - rad, 4, "Y")
    mat = Matrix.Translation((dx, 0.0, dz)) @ rot
    bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=16, radius1=radius, radius2=radius * 0.65, depth=length, matrix=mat)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(mesh)
    bm.free()
    return obj


def _create_lid_mesh(name: str, outer_r: float, thickness: float, knob_r: float, knob_h: float, segments: int = 32):
    profile = [
        [0.0, 0.0],
        [outer_r * 0.86, 0.0],
        [outer_r * 0.86, thickness * 0.6],
        [outer_r * 1.02, thickness * 0.6],
        [outer_r * 1.02, thickness * 1.5],
        [outer_r * 0.65, thickness * 2.4],
        [knob_r * 0.45, thickness * 2.4],
        [knob_r * 0.45, thickness * 2.4 + knob_h * 0.55],
        [knob_r, thickness * 2.4 + knob_h * 0.75],
        [knob_r, thickness * 2.4 + knob_h],
        [0.0, thickness * 2.4 + knob_h],
    ]
    return _create_revolved_mesh(name, profile, segments=segments)


def _join_and_export_obj(objs, out_path: Path):
    """Join all component meshes into ONE unified mesh so MuJoCo renders handles/spouts seamlessly!"""
    bpy.ops.object.select_all(action="DESELECT")
    for o in objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]
    if len(objs) > 1:
        bpy.ops.object.join()
    joined = bpy.context.view_layer.objects.active
    bpy.ops.object.select_all(action="DESELECT")
    joined.select_set(True)
    bpy.ops.wm.obj_export(
        filepath=str(out_path),
        export_selected_objects=True,
        forward_axis="Y",
        up_axis="Z",
    )


def build_from_recipe(recipe_path: Path, out_dir: Path) -> dict:
    recipe = json.loads(recipe_path.read_text(encoding="utf-8"))
    out_dir.mkdir(parents=True, exist_ok=True)
    name = recipe["name"]
    profile_m = [[float(r) / 1000.0, float(z) / 1000.0] for r, z in recipe["profile_rz_mm"]]
    segs = int(recipe.get("segments", 32))

    _clear_scene()
    body_objs = [_create_revolved_mesh(f"{name}_body", profile_m, segments=segs)]

    max_r = max(p[0] for p in profile_m)
    max_z = max(p[1] for p in profile_m)

    hcfg = recipe.get("handle")
    if hcfg:
        h_depth = float(hcfg.get("depth_mm", 22.0)) / 1000.0
        h_thick = float(hcfg.get("thickness_mm", 9.0)) / 1000.0
        z_lo = float(hcfg.get("z_low_ratio", 0.35)) * max_z
        z_hi = float(hcfg.get("z_high_ratio", 0.78)) * max_z
        body_objs.append(_create_handle_mesh(f"{name}_handle_pos", max_r, z_lo, z_hi, h_depth, h_thick, side_sign=1.0))
        if hcfg.get("mirror_dual", False):
            body_objs.append(_create_handle_mesh(f"{name}_handle_neg", max_r, z_lo, z_hi, h_depth, h_thick, side_sign=-1.0))

    scfg = recipe.get("spout")
    if scfg:
        body_objs.append(
            _create_spout_mesh(
                f"{name}_spout",
                max_r,
                float(scfg.get("z_ratio", 0.55)) * max_z,
                float(scfg.get("length_mm", 35.0)) / 1000.0,
                float(scfg.get("radius_mm", 9.0)) / 1000.0,
                float(scfg.get("angle_deg", 35.0)),
            )
        )

    parts_count = len(body_objs)
    body_obj_path = out_dir / f"{name}_body.obj"
    _join_and_export_obj(body_objs, body_obj_path)

    lid_obj_path = None
    lcfg = recipe.get("lid")
    if lcfg:
        lid_r = float(lcfg.get("radius_mm", max_r * 1000.0)) / 1000.0
        lid_t = float(lcfg.get("thickness_mm", 6.0)) / 1000.0
        knob_r = float(lcfg.get("knob_radius_mm", 11.0)) / 1000.0
        knob_h = float(lcfg.get("knob_height_mm", 16.0)) / 1000.0
        lid_obj = _create_lid_mesh(f"{name}_lid", lid_r, lid_t, knob_r, knob_h, segments=segs)
        lid_obj_path = out_dir / f"{name}_lid.obj"
        _join_and_export_obj([lid_obj], lid_obj_path)
        parts_count += 1

    manifest = {
        "name": name,
        "blender_version": ".".join(str(x) for x in bpy.app.version),
        "body_obj": str(body_obj_path),
        "lid_obj": str(lid_obj_path) if lid_obj_path else None,
        "max_radius_m": round(max_r, 5),
        "height_m": round(max_z, 5),
        "parts_count": parts_count,
        "joined_single_mesh": True,
        "recipe": recipe,
    }
    (out_dir / f"{name}_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("BLENDER_BUILD_OK:", json.dumps(manifest))
    return manifest


if __name__ == "__main__":
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--recipe", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    build_from_recipe(args.recipe, args.out)
