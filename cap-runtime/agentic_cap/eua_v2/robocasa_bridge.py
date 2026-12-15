"""Client bridge exposing persistent RoboCasa World Server (EUA 3.1) + catalog worker."""
from __future__ import annotations

import json
import os
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

DEFAULT_ROBOCASA_PYTHON = os.environ.get(
    "ROBOCASA_PYTHON", "/home/li/projects/robocasa-ws/.venv/bin/python"
)
ROBOCASA_SERVER_URL = os.environ.get("ROBOCASA_WORLD_SERVER_URL", "http://127.0.0.1:8125").rstrip("/")
WORKER_PATH = Path(__file__).resolve().parent / "robocasa_worker.py"
SERVER_PATH = Path(__file__).resolve().parent / "robocasa_world_server.py"


def _run_worker(args: list[str], timeout: int = 180) -> Dict[str, Any]:
    py = DEFAULT_ROBOCASA_PYTHON
    if not Path(py).exists():
        return {"ok": False, "error": f"RoboCasa python not found: {py}"}
    cmd = [py, str(WORKER_PATH), *args]
    env = os.environ.copy()
    env.setdefault("MUJOCO_GL", "egl")
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env)
    out = proc.stdout or ""
    s_tok, e_tok = "__ROBOCASA_JSON_START__", "__ROBOCASA_JSON_END__"
    if s_tok in out and e_tok in out:
        payload = out.split(s_tok, 1)[1].split(e_tok, 1)[0].strip()
        try:
            return json.loads(payload)
        except Exception as exc:
            return {"ok": False, "error": f"JSON parse failed: {exc}"}
    return {"ok": False, "error": f"Worker exited {proc.returncode}", "stderr": (proc.stderr or "")[-800:]}


def query_robocasa_catalog(query: str = "", limit: int = 40) -> Dict[str, Any]:
    return _run_worker(["catalog", "--query", query, "--limit", str(limit)], timeout=60)


def build_robocasa_kitchen(
    out_dir: str,
    task: str = "OpenCabinet",
    robot: str = "PandaOmron",
    layout_id: int = -1,
    style_id: int = -1,
    seed: int = 42,
    obj_registries: str = "objaverse,lightwheel",
    width: int = 512,
    height: int = 384,
    settle_steps: int = 5,
) -> Dict[str, Any]:
    return _run_worker(
        [
            "build",
            "--task", task,
            "--robot", robot,
            "--layout-id", str(layout_id),
            "--style-id", str(style_id),
            "--seed", str(seed),
            "--obj-registries", obj_registries,
            "--width", str(width),
            "--height", str(height),
            "--settle-steps", str(settle_steps),
            "--out-dir", out_dir,
        ],
        timeout=180,
    )


def ensure_world_server() -> bool:
    try:
        with urllib.request.urlopen(f"{ROBOCASA_SERVER_URL}/health", timeout=2) as r:
            if r.status == 200:
                return True
    except Exception:
        pass
    # Auto-launch persistent world server if not running
    py = DEFAULT_ROBOCASA_PYTHON
    if not Path(py).exists() or not SERVER_PATH.exists():
        return False
    log_f = open("/tmp/robocasa_world_server.log", "ab")
    subprocess.Popen(
        [py, str(SERVER_PATH), "--port", ROBOCASA_SERVER_URL.rsplit(":", 1)[-1]],
        stdout=log_f,
        stderr=log_f,
        stdin=subprocess.DEVNULL,
        start_new_session=True,
    )
    for _ in range(20):
        time.sleep(0.5)
        try:
            with urllib.request.urlopen(f"{ROBOCASA_SERVER_URL}/health", timeout=2) as r:
                if r.status == 200:
                    return True
        except Exception:
            continue
    return False


def _post_world(action: str, payload: Dict[str, Any], timeout: int = 240) -> Dict[str, Any]:
    if not ensure_world_server():
        return {"ok": False, "error": f"RoboCasa World Server unreachable at {ROBOCASA_SERVER_URL}"}
    raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        f"{ROBOCASA_SERVER_URL}/{action}",
        data=raw,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception as exc:
        return {"ok": False, "error": f"WorldServer '{action}' failed: {exc}"}


def rc_create_world(
    world_id: str,
    work_dir: str,
    task: str = "PickPlaceCounterToSink",
    layout_id: int = -1,
    style_id: int = -1,
    seed: int = 42,
    robot: str = "PandaOmron",
    obj_registries: str = "objaverse,lightwheel",
    width: int = 256,
    height: int = 256,
) -> Dict[str, Any]:
    return _post_world(
        "create_world",
        {
            "world_id": world_id,
            "work_dir": work_dir,
            "task": task,
            "layout_id": layout_id,
            "style_id": style_id,
            "seed": seed,
            "robot": robot,
            "obj_registries": obj_registries,
            "width": width,
            "height": height,
        },
        timeout=180,
    )


def rc_get_world_graph(world_id: str) -> Dict[str, Any]:
    return _post_world("get_world_graph", {"world_id": world_id}, timeout=30)


def rc_move_object(
    world_id: str,
    object_id: str,
    x: Optional[float] = None,
    y: Optional[float] = None,
    z: Optional[float] = None,
    dx: float = 0.0,
    dy: float = 0.0,
    dz: float = 0.0,
    relation: Optional[str] = None,
    anchor_id: Optional[str] = None,
    distance_m: float = 0.12,
) -> Dict[str, Any]:
    return _post_world(
        "move_object",
        {
            "world_id": world_id,
            "object_id": object_id,
            "x": x,
            "y": y,
            "z": z,
            "dx": dx,
            "dy": dy,
            "dz": dz,
            "relation": relation,
            "anchor_id": anchor_id,
            "distance_m": distance_m,
        },
        timeout=60,
    )


def rc_set_fixture_state(world_id: str, fixture_id: str, open_fraction: float = 0.75) -> Dict[str, Any]:
    return _post_world(
        "set_fixture_state",
        {"world_id": world_id, "fixture_id": fixture_id, "open_fraction": open_fraction},
        timeout=60,
    )


def rc_snapshot(world_id: str, label: str) -> Dict[str, Any]:
    return _post_world("snapshot", {"world_id": world_id, "label": label}, timeout=30)


def rc_restore(world_id: str, label: str) -> Dict[str, Any]:
    return _post_world("restore", {"world_id": world_id, "label": label}, timeout=30)


def rc_diff_world(world_id: str, label_a: str, label_b: Optional[str] = None) -> Dict[str, Any]:
    return _post_world("diff_world", {"world_id": world_id, "label_a": label_a, "label_b": label_b}, timeout=30)


def rc_observe(world_id: str, tag: str = "obs") -> Dict[str, Any]:
    return _post_world("observe", {"world_id": world_id, "tag": tag}, timeout=60)


def rc_verify_6layer(
    world_id: str,
    required_objects: Optional[List[str]] = None,
    required_fixtures: Optional[List[str]] = None,
    run_execution_check: bool = False,
) -> Dict[str, Any]:
    return _post_world(
        "verify_6layer",
        {
            "world_id": world_id,
            "required_objects": required_objects or [],
            "required_fixtures": required_fixtures or [],
            "run_execution_check": run_execution_check,
        },
        timeout=240,
    )


def rc_collect_from_world(world_id: str, out_dir: str, restore_after: bool = True) -> Dict[str, Any]:
    return _post_world(
        "collect_from_world",
        {"world_id": world_id, "out_dir": out_dir, "restore_after": restore_after},
        timeout=300,
    )


def rc_close_world(world_id: str) -> Dict[str, Any]:
    return _post_world("close_world", {"world_id": world_id}, timeout=30)


def rc_insert_object(
    world_id: str,
    category: str,
    object_id: Optional[str] = None,
    relation: str = "left_of",
    anchor_id: str = "obj",
    distance_m: float = 0.14,
    dx: float = 0.0,
    dy: float = 0.0,
    dz: float = 0.02,
) -> Dict[str, Any]:
    return _post_world(
        "insert_object",
        {
            "world_id": world_id,
            "category": category,
            "object_id": object_id,
            "relation": relation,
            "anchor_id": anchor_id,
            "distance_m": distance_m,
            "dx": dx,
            "dy": dy,
            "dz": dz,
        },
        timeout=120,
    )


def rc_replace_object(world_id: str, object_id: str, new_category: str) -> Dict[str, Any]:
    return _post_world("replace_object", {"world_id": world_id, "object_id": object_id, "new_category": new_category}, timeout=120)


def rc_remove_object(world_id: str, object_id: str) -> Dict[str, Any]:
    return _post_world("remove_object", {"world_id": world_id, "object_id": object_id}, timeout=120)


def rc_change_style(world_id: str, style_id: int) -> Dict[str, Any]:
    return _post_world("change_style", {"world_id": world_id, "style_id": int(style_id)}, timeout=120)


def rc_design_room_from_scratch(
    world_id: str,
    work_dir: str,
    width_m: float = 4.2,
    depth_m: float = 3.6,
    height_m: float = 3.0,
    style_id: int = 3,
    room_type: str = "kitchen",
    zones: Optional[Dict[str, Any]] = None,
    furniture: Optional[List[Dict[str, Any]]] = None,
    objects: Optional[List[Any]] = None,
    stools: Optional[List[Dict[str, Any]]] = None,
    seed: int = 42,
    width: int = 384,
    height: int = 288,
) -> Dict[str, Any]:
    return _post_world(
        "create_custom_room",
        {
            "world_id": world_id,
            "work_dir": work_dir,
            "width_m": width_m,
            "depth_m": depth_m,
            "height_m": height_m,
            "style_id": style_id,
            "room_type": room_type,
            "zones": zones,
            "furniture": furniture,
            "objects": objects or [],
            "stools": stools or [],
            "seed": seed,
            "width": width,
            "height": height,
        },
        timeout=180,
    )


def rc_apply_rules(world_id: str, rule_spec: Dict[str, Any], auto_solve: bool = True) -> Dict[str, Any]:
    return _post_world("apply_rules", {"world_id": world_id, "rule_spec": rule_spec, "auto_solve": auto_solve}, timeout=120)


def rc_repair_world(world_id: str, edge_margin_m: float = 0.06, min_clearance_m: float = 0.055) -> Dict[str, Any]:
    return _post_world("repair_world", {"world_id": world_id, "edge_margin_m": edge_margin_m, "min_clearance_m": min_clearance_m}, timeout=60)


def rc_insert_custom_mjcf(
    world_id: str,
    mjcf_path: str,
    object_id: str = "blender_custom_01",
    relation: str = "left_of",
    anchor_id: str = "obj",
    distance_m: float = 0.16,
) -> Dict[str, Any]:
    return _post_world(
        "insert_custom_mjcf",
        {"world_id": world_id, "mjcf_path": mjcf_path, "object_id": object_id, "relation": relation, "anchor_id": anchor_id, "distance_m": distance_m},
        timeout=120,
    )


def rc_generate_variants(
    world_id: str,
    out_dir: str,
    axes: Optional[List[str]] = None,
    target_object: Optional[str] = None,
) -> Dict[str, Any]:
    return _post_world(
        "generate_variants",
        {"world_id": world_id, "out_dir": out_dir, "axes": axes, "target_object": target_object},
        timeout=240,
    )


def rc_set_physics(
    world_id: str,
    target_id: str,
    mass_kg: Optional[float] = None,
    friction: Optional[float] = None,
    damping: Optional[float] = None,
) -> Dict[str, Any]:
    return _post_world("set_physics", {"world_id": world_id, "target_id": target_id, "mass_kg": mass_kg, "friction": friction, "damping": damping}, timeout=30)


def rc_set_lighting(
    world_id: str,
    intensity: Optional[float] = None,
    ambient: Optional[float] = None,
    color_rgb: Optional[List[float]] = None,
    light_pos_offset: Optional[List[float]] = None,
) -> Dict[str, Any]:
    return _post_world("set_lighting", {"world_id": world_id, "intensity": intensity, "ambient": ambient, "color_rgb": color_rgb, "light_pos_offset": light_pos_offset}, timeout=30)


def rc_define_task(world_id: str, goals: List[Dict[str, Any]], language: str = "") -> Dict[str, Any]:
    return _post_world("define_task", {"world_id": world_id, "goals": goals, "language": language}, timeout=30)


def rc_check_task(world_id: str) -> Dict[str, Any]:
    return _post_world("check_task", {"world_id": world_id}, timeout=30)


def rc_search_assets(
    query: str = "",
    room_type: str = "",
    source: str = "",
    kind: str = "",
    limit: int = 30,
) -> Dict[str, Any]:
    return _post_world(
        "search_assets",
        {"query": query, "room_type": room_type, "source": source, "kind": kind, "limit": limit},
        timeout=30,
    )


def rc_add_furniture(
    world_id: str,
    furniture_type: str,
    name: Optional[str] = None,
    x: float = 2.0,
    y: float = -1.8,
    yaw_deg: float = 0.0,
    width: Optional[float] = None,
    depth: Optional[float] = None,
    height: Optional[float] = None,
    wood_style: str = "oak",
) -> Dict[str, Any]:
    return _post_world(
        "add_furniture",
        {
            "world_id": world_id,
            "furniture": {
                "type": furniture_type,
                "name": name,
                "x": x,
                "y": y,
                "yaw_deg": yaw_deg,
                "width": width,
                "depth": depth,
                "height": height,
                "wood_style": wood_style,
            },
        },
        timeout=60,
    )


def rc_render_free_cam(
    world_id: str,
    azimuth_deg: float = 45.0,
    elevation_deg: float = -28.0,
    distance_m: float = 3.2,
    lookat: Optional[List[float]] = None,
    fovy: float = 58.0,
    width: int = 512,
    height: int = 384,
    tag: str = "freecam",
) -> Dict[str, Any]:
    return _post_world(
        "render_free_cam",
        {
            "world_id": world_id,
            "azimuth_deg": azimuth_deg,
            "elevation_deg": elevation_deg,
            "distance_m": distance_m,
            "lookat": lookat,
            "fovy": fovy,
            "width": width,
            "height": height,
            "tag": tag,
        },
        timeout=30,
    )


def rc_check_penetrations(world_id: str, threshold_m: float = -0.008) -> Dict[str, Any]:
    return _post_world("check_penetrations", {"world_id": world_id, "threshold_m": threshold_m}, timeout=20)


def rc_export_xml(world_id: str, out_path: Optional[str] = None) -> Dict[str, Any]:
    return _post_world("export_xml", {"world_id": world_id, "out_path": out_path}, timeout=20)
