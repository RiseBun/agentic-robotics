#!/usr/bin/env python3
"""Native MuJoCo 3.3.1 Interactive 360° Free-Roam Explorer for EUA 3.3 Multi-Room Worlds.

Opens ANY from-scratch room (living_room, study, bedroom, open_living_kitchen) OR any
exported live world XML directly in a real hardware-accelerated MuJoCo OpenGL window on
Thor's desktop (DISPLAY=:1).

Controls:
  - Left Mouse Drag  : 360° Orbit / Rotate around focus point
  - Right Mouse Drag : Pan / Fly freely across the room
  - Mouse Scroll     : Zoom in/out (inspect GSO books/speakers up close or full-room bird's eye)
  - Double Click     : Snap camera focus onto any furniture or object
  - Tab / [ / ]      : Cycle cameras (free camera, room_overview, robot left/right/wrist)
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, "/home/li/projects/agentic-robotics/cap-runtime")


def main() -> None:
    ap = argparse.ArgumentParser(description="Explore an EUA 3.3 room in native MuJoCo 3.3.1 viewer.")
    ap.add_argument("--room-type", default="living_room", choices=["living_room", "study", "bedroom", "open_living_kitchen", "kitchen"])
    ap.add_argument("--xml", default="", help="Optional existing exported MuJoCo XML path to open directly")
    ap.add_argument("--style-id", type=int, default=3)
    ap.add_argument("--duration", type=float, default=600.0, help="Seconds to keep viewer open (0 = until closed)")
    args = ap.parse_args()

    xml_path = args.xml
    if not xml_path:
        from agentic_cap.eua_v2.robocasa_bridge import rc_design_room_from_scratch, rc_export_xml, rc_close_world
        wid = f"explore_{args.room_type}_{int(time.time())}"
        objs_map = {
            "living_room": [
                {"name": "book_01", "category": "gso:book", "surface": "coffee_table_1.top"},
                {"name": "speaker_01", "category": "gso:speaker", "surface": "coffee_table_1.top"},
                {"name": "mug_01", "category": "gso:mug", "surface": "coffee_table_1.top"},
                {"name": "clock_01", "category": "gso:clock", "surface": "bookshelf_1.level_2"},
            ],
            "study": [
                {"name": "keyboard_01", "category": "gso:keyboard", "surface": "study_desk_1.top"},
                {"name": "mouse_01", "category": "gso:mouse", "surface": "study_desk_1.top"},
                {"name": "headphone_01", "category": "gso:headphone", "surface": "study_desk_1.top"},
                {"name": "book_01", "category": "gso:book", "surface": "bookshelf_1.level_2"},
            ],
            "open_living_kitchen": [
                "apple",
                {"name": "speaker_01", "category": "gso:speaker", "surface": "coffee_table_1.top"},
                {"name": "book_01", "category": "gso:book", "surface": "coffee_table_1.top"},
            ],
        }
        print(f"[EUA Explore] Compiling {args.room_type} via World Server...")
        res = rc_design_room_from_scratch(
            world_id=wid,
            work_dir=f"/tmp/eua_explore/{wid}",
            room_type=args.room_type,
            style_id=args.style_id,
            objects=objs_map.get(args.room_type, []),
            width=256,
            height=192,
        )
        assert res.get("ok"), f"Failed to build room: {res}"
        ex = rc_export_xml(wid)
        xml_path = ex["xml_path"]
        rc_close_world(wid)
        print(f"[EUA Explore] Exported zero-clipping XML: {xml_path}")

    import mujoco
    import mujoco.viewer

    model = mujoco.MjModel.from_xml_path(xml_path)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    print(f"[EUA Explore] Launching native MuJoCo 3.3.1 viewer on DISPLAY={os.environ.get('DISPLAY', '')}...")
    with mujoco.viewer.launch_passive(model, data) as viewer:
        # Start with a clean free-orbit camera looking at the center of the room!
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        viewer.cam.lookat[:] = [2.2, -1.9, 0.72]
        viewer.cam.distance = 4.2
        viewer.cam.azimuth = 135.0
        viewer.cam.elevation = -28.0
        t0 = time.time()
        while viewer.is_running():
            mujoco.mj_step(model, data)
            viewer.sync()
            if args.duration > 0 and (time.time() - t0) >= args.duration:
                break
            time.sleep(0.01)


if __name__ == "__main__":
    main()
