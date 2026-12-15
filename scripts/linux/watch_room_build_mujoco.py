#!/usr/bin/env python3
"""Native MuJoCo 3.3.1 Interactive 3D Viewer for EUA 3.2 Step-by-Step Room Construction & Free Roaming.

Runs directly on Thor's desktop (`DISPLAY=:1`, `XAUTHORITY=/run/user/2002/gdm/Xauthority`).
Watch the room build itself from a 100% blank floor in 6 progressive stages, then freely
roam/orbit/zoom/interact with doors, drawers, objects, and PandaOmron in native 60 FPS MuJoCo!
"""
from __future__ import annotations

import argparse
import copy
import glob
import os
import sys
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

# Ensure GLFW uses native desktop OpenGL (not headless EGL!)
os.environ["MUJOCO_GL"] = "glfw"

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "cap-runtime" / "agentic_cap" / "eua_v2"))

import robosuite
import robocasa  # noqa: F401
from robosuite.controllers import load_composite_controller_config
from robosuite.models.objects import MujocoXMLObject

from room_compiler import CompositionalRoomSpec
from rule_engine import repair_objects_to_valid_surfaces, solve_rules


def _set_wide_overview_camera(viewer, azimuth: float = 132.0) -> None:
    viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    viewer.cam.lookat[:] = [2.05, -1.65, 1.05]
    viewer.cam.distance = 4.65
    viewer.cam.azimuth = azimuth
    viewer.cam.elevation = -26.0


def _build_stage_spec(stage: int, style_id: int = 3) -> CompositionalRoomSpec:
    room = CompositionalRoomSpec(width_m=4.2, depth_m=3.6, height_m=3.0, style_id=style_id)
    if stage >= 2:
        north_bottom = [
            {"type": "counter", "width": 0.95},
            {"type": "sink", "width": 0.95},
            {"type": "counter", "width": 0.75},
            {"type": "stove", "width": 0.76},
            {"type": "counter", "width": 0.75},
        ]
        north_top = []
        north_apps = []
        if stage >= 3:
            north_top = [
                {"type": "hinge_cabinet", "width": 0.95},
                {"type": "hinge_cabinet", "width": 0.95},
                {"type": "hinge_cabinet", "width": 0.75},
                {"type": "microwave", "width": 0.76},
                {"type": "hinge_cabinet", "width": 0.75},
            ]
            north_apps = [{"type": "coffee_machine"}]
        room.add_wall_zone(wall="north", bottom_items=north_bottom, top_items=north_top, appliances=north_apps)
    if stage >= 4:
        room.add_wall_zone(
            wall="west",
            start_offset_m=0.80,
            bottom_items=[{"type": "fridge", "width": 0.90}, {"type": "counter", "width": 1.10}],
            top_items=[{"type": "hinge_cabinet", "width": 1.10}],
        )
    if stage >= 5:
        room.add_wall_zone(wall="island", bottom_items=[{"type": "counter", "width": 1.50}])
        room.add_stool(x=1.7, y=-2.8, yaw_deg=0.0)
        room.add_stool(x=2.4, y=-2.8, yaw_deg=0.0)
    return room


def _compile_stage_env(stage: int, style_id: int = 3, with_objects: bool = False):
    room = _build_stage_spec(stage, style_id=style_id)
    layout_dict = room.compile_layout_dict()
    ctrl = load_composite_controller_config(robot="PandaOmron")
    env = robosuite.make(
        env_name="Kitchen",
        robots="PandaOmron",
        controller_configs=ctrl,
        layout_ids=layout_dict,
        style_ids=style_id,
        has_renderer=False,
        has_offscreen_renderer=False,
        use_camera_obs=False,
        obj_registries=("objaverse", "lightwheel"),
        seed=42,
        ignore_done=True,
    )
    obs = env.reset()

    if with_objects:
        ep_meta = copy.deepcopy(env.get_ep_meta())
        ep_meta.setdefault("object_cfgs", [])
        # Place Objaverse/Lightwheel objects on the island & north counter
        island_c = [k for k in env.fixtures if "island" in k.lower() and "counter" in k.lower()]
        north_c = [k for k in env.fixtures if "main_group" in k.lower() and "counter" in k.lower() and "sink" not in k.lower()]
        ref_a = north_c[-1] if north_c else next(iter(env.fixtures.keys()))
        ref_b = island_c[0] if island_c else ref_a
        for idx, (cat, ref) in enumerate([("apple", ref_a), ("mug", ref_a), ("bottled_water", ref_b)]):
            ep_meta["object_cfgs"].append({
                "name": f"{cat}_{idx + 1:02d}",
                "type": "object",
                "obj_groups": cat,
                "placement": {"fixture": ref, "size": (0.50, 0.35), "pos": (0.0, 0.0)},
            })
        env.set_ep_meta(ep_meta)
        obs = env.reset()

        # Also inject our Matpool 3090 Blender 5.0 blue ceramic pot onto the island!
        blender_xmls = sorted(glob.glob(str(REPO_ROOT / "research" / "blender_*" / "**" / "*pot*.xml"), recursive=True))
        blender_xmls = [x for x in blender_xmls if "lid" not in Path(x).name.lower()]
        if blender_xmls:
            pot_obj = MujocoXMLObject(fname=blender_xmls[0], name="blender_blue_pot", joints=[dict(type="free", damping="0.0005")])
            env.objects["blender_blue_pot"] = pot_obj
            env.model.merge_objects([pot_obj])
            env.reset_from_xml_string(env.model.get_xml())
            if island_c:
                isl_p = np.asarray(env.fixtures[island_c[0]].pos, dtype=np.float64)
                jname = pot_obj.joints[0]
                q = np.array(env.sim.data.get_joint_qpos(jname), dtype=np.float64).copy()
                q[:3] = np.array([isl_p[0] + 0.25, isl_p[1], isl_p[2] + 0.50], dtype=np.float64)
                env.sim.data.set_joint_qpos(jname, q)
                env.sim.forward()

        # Run neuro-symbolic spatial rule solve + Tier-1 surface repair
        solve_rules(
            env,
            obs,
            {
                "spatial_rules": [
                    {"type": "on_surface", "object": "apple_01", "surface": "counter", "edge_margin_m": 0.06},
                    {"type": "relative", "object": "mug_02", "relation": "left_of", "anchor": "apple_01", "distance_m": 0.14},
                    {"type": "min_clearance", "objects": "all", "min_m": 0.05},
                ]
            },
        )
        repair_objects_to_valid_surfaces(env, edge_margin_m=0.05, min_clearance_m=0.055, only_invalid=True)

    # Settle physics a few steps
    zero = np.zeros(env.action_dim, dtype=np.float64)
    for _ in range(8):
        env.step(zero)
    return env


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--style-id", type=int, default=3)
    ap.add_argument("--stage-sec", type=float, default=3.8, help="Seconds to show each construction stage (1..5)")
    args = ap.parse_args()

    stage_labels = {
        1: "Stage 1/6: 空白地板 + 四面墙体 + 墙面插座开关 (From-Scratch Empty Room)",
        2: "Stage 2/6: + 北墙台面 + 自动挖孔水槽 + 四眼电灶 + 下方抽屉柜",
        3: "Stage 3/6: + 北墙吊柜 + 嵌入式微波炉 + 台面咖啡机",
        4: "Stage 4/6: + 西墙双开门冰箱 + 扩展台面与吊柜",
        5: "Stage 5/6: + 中央 1.5m 岛台 + 双吧台椅",
        6: "Stage 6/6: + Objaverse 苹果/马克杯/水瓶 + Blender 5.0 蓝陶瓷锅 + 规则求解完成 — 请自由游览！",
    }

    az = 130.0
    for st in range(1, 6):
        print(f"\n>>> {stage_labels[st]}", flush=True)
        env = _compile_stage_env(st, style_id=args.style_id, with_objects=False)
        m = env.sim.model._model
        d = env.sim.data._data
        with mujoco.viewer.launch_passive(m, d) as viewer:
            _set_wide_overview_camera(viewer, azimuth=az)
            t0 = time.time()
            while viewer.is_running() and (time.time() - t0) < args.stage_sec:
                mujoco.mj_step(m, d)
                az = (az + 0.18) % 360.0
                viewer.cam.azimuth = az
                viewer.sync()
                time.sleep(0.02)
        env.close()

    print(f"\n>>> {stage_labels[6]}", flush=True)
    print("操作指南: 左键旋转 | 右键平移 | 滚轮缩放 | Ctrl+右键拖拽任意物体/柜门/抽屉 | 关闭窗口退出", flush=True)
    env = _compile_stage_env(6, style_id=args.style_id, with_objects=True)
    m = env.sim.model._model
    d = env.sim.data._data
    with mujoco.viewer.launch_passive(m, d) as viewer:
        _set_wide_overview_camera(viewer, azimuth=135.0)
        while viewer.is_running():
            mujoco.mj_step(m, d)
            viewer.sync()
            time.sleep(0.015)
    env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
