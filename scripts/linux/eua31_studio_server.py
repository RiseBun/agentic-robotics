#!/usr/bin/env python3
"""EUA 3.1 Live Interactive Studio (Persistent Multi-Turn RoboCasa Kitchen Builder & Editor).

Features:
  - One-sentence batch/sequential scene generation (scenes appear one-by-one in the left queue)
  - Persistent multi-turn natural-language editing on the SAME live kitchen (gpt-5.6-terra or local Qwen 27B)
  - Real-time 3-view MuJoCo RGB preview (Left / Right / Eye-in-Hand) auto-refreshing after every tool call
  - Interactive Object & Articulated Fixture inspector (nudge XYZ, open/close doors/drawers, snapshot, rollback)
  - Independent G1-G6 6-layer verification & exact-world LeRobot v2.1 dataset collection
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
import traceback
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import parse_qs, urlparse

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "cap-runtime"))

from agentic_cap.eua_v2.robocasa_bridge import (
    ensure_world_server,
    query_robocasa_catalog,
    rc_collect_from_world,
    rc_create_world,
    rc_diff_world,
    rc_get_world_graph,
    rc_move_object,
    rc_observe,
    rc_restore,
    rc_set_fixture_state,
    rc_snapshot,
    rc_verify_6layer,
    rc_insert_object,
    rc_replace_object,
    rc_remove_object,
    rc_change_style,
    rc_design_room_from_scratch,
    rc_apply_rules,
    rc_repair_world,
    rc_set_physics,
    rc_set_lighting,
    rc_define_task,
    rc_check_task,
    rc_search_assets,
    rc_add_furniture,
    rc_render_free_cam,
    rc_export_xml,
)

STUDIO_WORK_ROOT = REPO_ROOT / "research" / "eua31_studio_sessions"
STUDIO_WORK_ROOT.mkdir(parents=True, exist_ok=True)


SYSTEM_PROMPT = """你是 EUA 3.1（Environment-Use Agent，可控具身环境构建与实时编辑智能体），直接控制一个常驻的 RoboCasa 1.0.1 物理世界服务器（含 66 种厨房户型 × 61 种装修风格、374 个任务、71,677 个 Objaverse/Lightwheel 资产、移动基座 PandaOmron 机械臂）。

核心工作原则：
1. **逐个生成多场景**：当用户要求“连续生成 N 个场景/变体”时，请为每个场景使用不同的 `world_id`（例如 `kitchen_01`, `kitchen_02`, ...）和不同的 `layout_id`/`style_id`/`seed`，逐个调用 `rc_create_world` 并调用 `rc_verify_6layer` 验收，让用户实时看到场景一个一个出现。
2. **持续实时编辑同一场景**：当用户说“在当前厨房把 XX 移到左边 / 把门打开 / 回滚 / 验收 / 采集数据”时，直接对当前活跃的 `world_id` 调用 `rc_move_object`、`rc_set_fixture_state`、`rc_snapshot`、`rc_restore`、`rc_diff_world`、`rc_verify_6layer`、`rc_collect_data`，**不要**重建新厨房除非用户明确要求新建。
3. **先查后改**：移动物体或开关门前，如果不确定精确 `object_id` 或 `fixture_id`，先调用 `rc_get_world_graph` 查看当前场景的物体和可动关节列表（通常主目标物体叫 `obj`，吊柜叫 `cab_*`，抽屉叫 `drawer_*`，微波炉叫 `microwave_*`）。
4. **视觉与物理联合验收**：每次新建或关键修改后，调用 `rc_verify_6layer` 检查 G1–G5，并结合返回的多视角渲染图做简明中文总结。
5. 回复简洁、清晰、基于真实工具返回数据，不编造坐标或状态。"""


STUDIO_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_robocasa_kitchens",
            "description": "Search 374 RoboCasa kitchen tasks and 198 object categories by keyword.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Keyword e.g. 'sink', 'microwave', 'cabinet', 'drawer', 'stove'"},
                    "limit": {"type": "integer", "default": 15},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "rc_design_room_from_scratch",
            "description": "Design and compile a BRAND-NEW custom room from a 100% BLANK FLOOR (NO preset templates!). Specify room dimensions (width_m, depth_m), style_id (1..61), wall zones ('north', 'west', 'east', 'island') with bottom_items (counter/sink/stove/dishwasher/fridge), top_items (hinge_cabinet/microwave/open_cabinet), appliances (coffee_machine/toaster/blender/electric_kettle), and optional initial objects (apple/mug/bowl/plate/etc.).",
            "parameters": {
                "type": "object",
                "properties": {
                    "world_id": {"type": "string", "description": "Unique room ID e.g. 'custom_l_kitchen_01'"},
                    "width_m": {"type": "number", "default": 4.2},
                    "depth_m": {"type": "number", "default": 3.6},
                    "style_id": {"type": "integer", "default": 3},
                    "zones": {
                        "type": "object",
                        "description": "Dict mapping wall name ('north','west','east','island') to {bottom_items:[{type,width}], top_items:[{type,width}], appliances:[{type}], start_offset_m:0.0}",
                    },
                    "objects": {"type": "array", "items": {"type": "string"}, "description": "Initial countertop objects e.g. ['apple', 'mug']"},
                },
                "required": ["world_id", "zones"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "rc_create_world",
            "description": "Create a new persistent live RoboCasa kitchen world (stays alive for continuous editing). Use unique world_id when generating multiple scenes one by one.",
            "parameters": {
                "type": "object",
                "properties": {
                    "world_id": {"type": "string", "description": "Unique scene ID e.g. 'kitchen_01'"},
                    "task": {"type": "string", "default": "PickPlaceCounterToSink"},
                    "layout_id": {"type": "integer", "default": -1, "description": "1..66 or -1 for auto"},
                    "style_id": {"type": "integer", "default": -1, "description": "1..61 or -1 for auto"},
                    "seed": {"type": "integer", "default": 42},
                    "obj_registries": {"type": "string", "default": "objaverse,lightwheel"},
                },
                "required": ["world_id", "task"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "rc_switch_world",
            "description": "Switch the active live kitchen to an already created world_id.",
            "parameters": {
                "type": "object",
                "properties": {"world_id": {"type": "string"}},
                "required": ["world_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "rc_get_world_graph",
            "description": "Inspect the current active kitchen's WorldSpec 3.0 scene graph (objects, articulated fixtures with door open fractions, robot pose, snapshots).",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "rc_move_object",
            "description": "Move an object in the active live kitchen by relative offset (dx,dy,dz in meters), absolute (x,y,z), or semantic relation (left_of/right_of/front_of/behind anchor_id).",
            "parameters": {
                "type": "object",
                "properties": {
                    "object_id": {"type": "string", "default": "obj"},
                    "dx": {"type": "number", "default": 0.0},
                    "dy": {"type": "number", "default": 0.0},
                    "dz": {"type": "number", "default": 0.0},
                    "x": {"type": "number"},
                    "y": {"type": "number"},
                    "z": {"type": "number"},
                    "relation": {"type": "string", "enum": ["left_of", "right_of", "front_of", "behind"]},
                    "anchor_id": {"type": "string"},
                    "distance_m": {"type": "number", "default": 0.12},
                },
                "required": ["object_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "rc_set_fixture_state",
            "description": "Open or close a cabinet door, drawer, microwave, or fridge in the active live kitchen to open_fraction in [0.0, 1.0].",
            "parameters": {
                "type": "object",
                "properties": {
                    "fixture_id": {"type": "string", "description": "Exact fixture id or substring like 'cab', 'microwave', 'drawer', 'fridge'"},
                    "open_fraction": {"type": "number", "default": 0.75},
                },
                "required": ["fixture_id", "open_fraction"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "rc_snapshot",
            "description": "Save an exact MuJoCo state snapshot of the active kitchen.",
            "parameters": {"type": "object", "properties": {"label": {"type": "string"}}, "required": ["label"]},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "rc_restore",
            "description": "Rollback the active kitchen to a saved snapshot label.",
            "parameters": {"type": "object", "properties": {"label": {"type": "string"}}, "required": ["label"]},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "rc_diff_world",
            "description": "Compute exact numerical diff between two snapshots (or snapshot vs current).",
            "parameters": {
                "type": "object",
                "properties": {"label_a": {"type": "string"}, "label_b": {"type": "string"}},
                "required": ["label_a"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "rc_verify_6layer",
            "description": "Run independent G1-G5 (and optional G6 execution) verification on the active kitchen.",
            "parameters": {
                "type": "object",
                "properties": {
                    "required_objects": {"type": "array", "items": {"type": "string"}},
                    "required_fixtures": {"type": "array", "items": {"type": "string"}},
                    "run_execution_check": {"type": "boolean", "default": False},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "rc_insert_object",
            "description": "Dynamically insert a BRAND-NEW 3D object (any of 198 Objaverse/Lightwheel categories: mug, apple, banana, bowl, plate, bottle, kettle, teapot, bread, can, milk, cup, etc.) into the active live kitchen while keeping all existing objects and fixture states intact.",
            "parameters": {
                "type": "object",
                "properties": {
                    "category": {"type": "string", "description": "Category name e.g. 'mug', 'apple', 'bowl', 'kettle', 'bottled_water', 'banana'"},
                    "object_id": {"type": "string", "description": "Optional unique ID e.g. 'red_mug_01'"},
                    "relation": {"type": "string", "enum": ["left_of", "right_of", "front_of", "behind"], "default": "left_of"},
                    "anchor_id": {"type": "string", "default": "obj"},
                    "distance_m": {"type": "number", "default": 0.14},
                },
                "required": ["category"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "rc_replace_object",
            "description": "Replace an existing object in the active live kitchen with a different 3D category (e.g., replace 'obj' with 'apple' or 'mug') at its exact current position.",
            "parameters": {
                "type": "object",
                "properties": {
                    "object_id": {"type": "string"},
                    "new_category": {"type": "string"},
                },
                "required": ["object_id", "new_category"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "rc_remove_object",
            "description": "Remove an object from the active live kitchen while keeping all other objects intact.",
            "parameters": {
                "type": "object",
                "properties": {"object_id": {"type": "string"}},
                "required": ["object_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "rc_change_style",
            "description": "Change the active kitchen's interior design style (style_id 1..61) while preserving ALL existing object positions and fixture door/drawer states.",
            "parameters": {
                "type": "object",
                "properties": {"style_id": {"type": "integer", "description": "New style ID 1..61"}},
                "required": ["style_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "rc_apply_rules",
            "description": "Fill the declarative RuleSpec template and let the deterministic neuro-symbolic solver solve + audit all rules (architecture_rules: min_aisle_width/door_swing_clearance/vertical_pair; spatial_rules: on_surface/relative/min_clearance; perception_task_rules: occlusion/reachable). Returns per-rule PASS/FAIL + exact measured values.",
            "parameters": {
                "type": "object",
                "properties": {
                    "rule_spec": {"type": "object", "description": "Dict with optional keys: architecture_rules, spatial_rules, perception_task_rules"},
                    "auto_solve": {"type": "boolean", "default": True},
                },
                "required": ["rule_spec"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "rc_repair_world",
            "description": "Run Tier-1 deterministic physical self-repair: project fallen/out-of-bounds objects onto nearest valid counter with safe edge margin and push apart any overlapping objects.",
            "parameters": {
                "type": "object",
                "properties": {
                    "edge_margin_m": {"type": "number", "default": 0.06},
                    "min_clearance_m": {"type": "number", "default": 0.055},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "rc_set_physics",
            "description": "Live-edit MuJoCo dynamics of an object or fixture (mass_kg with inertia scaling, sliding friction, joint damping) without recompiling.",
            "parameters": {
                "type": "object",
                "properties": {
                    "target_id": {"type": "string"},
                    "mass_kg": {"type": "number"},
                    "friction": {"type": "number"},
                    "damping": {"type": "number"},
                },
                "required": ["target_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "rc_set_lighting",
            "description": "Live-edit room lighting intensity (e.g. 0.3..1.4), ambient level, RGB tint [r,g,b], or light_pos_offset [dx,dy,dz].",
            "parameters": {
                "type": "object",
                "properties": {
                    "intensity": {"type": "number"},
                    "ambient": {"type": "number"},
                    "color_rgb": {"type": "array", "items": {"type": "number"}},
                    "light_pos_offset": {"type": "array", "items": {"type": "number"}},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "rc_define_task",
            "description": "Attach a dynamic verifiable TaskSpec (goals: [{predicate: 'inside'|'on_top'|'door_state'|'near', object, container/target/fixture}]) to any from-scratch room so it can be auto-verified and collected into LeRobot v2.1.",
            "parameters": {
                "type": "object",
                "properties": {
                    "language": {"type": "string"},
                    "goals": {"type": "array", "items": {"type": "object"}},
                },
                "required": ["goals"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "rc_search_assets",
            "description": "Search the unified 231-entry EUA 3D asset catalog across 12 parametric non-kitchen furniture types, 45 real 3D-scanned Google Scanned Objects (books, speakers, clocks, keyboards, mice, headsets, vases, organizers, toys), 150 RoboCasa categories, and Blender custom assets.",
            "parameters": {"type": "object", "properties": {"query": {"type": "string"}, "room_type": {"type": "string"}, "source": {"type": "string"}, "kind": {"type": "string"}, "limit": {"type": "integer"}}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "rc_add_furniture",
            "description": "Hot-insert a parametric PBR furniture piece (sofa, coffee_table, bookshelf, tv_console, study_desk, dining_table, chair, floor_lamp, rug, bed, nightstand, potted_plant) into the active live room.",
            "parameters": {"type": "object", "properties": {"furniture_type": {"type": "string"}, "name": {"type": "string"}, "x": {"type": "number"}, "y": {"type": "number"}, "yaw_deg": {"type": "number"}, "wood_style": {"type": "string"}}, "required": ["furniture_type", "x", "y"]},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "rc_check_task",
            "description": "Evaluate whether the active room currently satisfies its bound TaskSpec (or RoboCasa native success check).",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "rc_collect_data",
            "description": "Collect a verified mobile-arm LeRobot v2.1 trajectory directly on THIS EXACT active edited kitchen.",
            "parameters": {
                "type": "object",
                "properties": {"out_subdir": {"type": "string", "default": "lerobot_exact"}},
            },
        },
    },
]


def _call_llm(messages: List[Dict[str, Any]], backend: str) -> Dict[str, Any]:
    if backend == "local_qwen":
        url = os.environ.get("LOCAL_VLLM_URL", "http://127.0.0.1:8000/v1/chat/completions")
        model = os.environ.get("LOCAL_VLLM_MODEL", "Qwen/Qwen3.8-27B-FP8")
        api_key = None
    else:
        base = os.environ.get("EUA_API_BASE", "").rstrip("/")
        url = f"{base}/chat/completions"
        model = os.environ.get("EUA_MODEL", "gpt-5.6-terra")
        api_key = os.environ.get("EUA_API_KEY")

    payload: Dict[str, Any] = {
        "model": model,
        "messages": messages,
        "tools": STUDIO_TOOLS,
        "tool_choice": "auto",
    }
    if str(model).lower().startswith("gpt-"):
        payload["max_completion_tokens"] = 2048
    else:
        payload["temperature"] = 0.2
        payload["max_tokens"] = 2048

    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
    last_err = None
    for attempt in range(4):
        try:
            with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=120) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            last_err = exc
            if attempt < 3:
                time.sleep(1.5 * (attempt + 1))
                continue
            raise last_err


class StudioState:
    def __init__(self):
        self.lock = threading.Lock()
        self.session_dir = STUDIO_WORK_ROOT / f"session_{time.strftime('%Y%m%d_%H%M%S')}"
        self.session_dir.mkdir(parents=True, exist_ok=True)
        self.backend = "gpt56" if os.environ.get("EUA_API_KEY") else "local_qwen"
        self.busy = False
        self.status_text = "就绪 — 输入一句话开始逐个生成场景并实时编辑"
        self.active_world_id: Optional[str] = None
        self.worlds: Dict[str, Dict[str, Any]] = {}  # world_id -> summary metadata & latest panel_path
        self.chat_history: List[Dict[str, Any]] = []  # UI-facing messages
        self.llm_messages: List[Dict[str, Any]] = [{"role": "system", "content": SYSTEM_PROMPT}]
        self.logs: List[Dict[str, Any]] = []
        self.image_version = 0

    def add_log(self, kind: str, text: str) -> None:
        with self.lock:
            self.logs.append({"ts": time.strftime("%H:%M:%S"), "kind": kind, "text": text})
            if len(self.logs) > 200:
                self.logs = self.logs[-200:]

    def _refresh_world_meta(self, wid: str, panel_path: Optional[str] = None, verification: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        g_res = rc_get_world_graph(wid)
        graph = g_res.get("world_graph") if g_res.get("ok") else {}
        with self.lock:
            entry = self.worlds.get(wid, {"world_id": wid})
            entry["world_graph"] = graph
            entry["task"] = graph.get("task", entry.get("task", ""))
            entry["task_language"] = graph.get("task_language", "")
            entry["layout_id"] = graph.get("layout_id", -1)
            entry["style_id"] = graph.get("style_id", -1)
            entry["revision"] = graph.get("revision", 0)
            entry["num_fixtures"] = graph.get("num_fixtures", 0)
            entry["num_objects"] = graph.get("num_objects", 0)
            if panel_path:
                entry["panel_path"] = panel_path
                self.image_version += 1
            if verification is not None:
                entry["verification"] = verification
            elif graph.get("verification"):
                entry["verification"] = graph["verification"]
            self.worlds[wid] = entry
            self.active_world_id = wid
            return entry

    def execute_studio_tool(self, name: str, args: Dict[str, Any]) -> Dict[str, Any]:
        self.add_log("tool", f"调用 {name}({json.dumps(args, ensure_ascii=False)[:140]})")
        if name == "search_robocasa_kitchens":
            return query_robocasa_catalog(query=str(args.get("query", "")), limit=int(args.get("limit", 15)))

        if name == "rc_design_room_from_scratch":
            wid = str(args.get("world_id") or f"custom_room_{len(self.worlds) + 1:02d}")
            wdir = str(self.session_dir / wid)
            res = rc_design_room_from_scratch(
                world_id=wid,
                work_dir=wdir,
                width_m=float(args.get("width_m", 4.2)),
                depth_m=float(args.get("depth_m", 3.6)),
                style_id=int(args.get("style_id", 3)),
                room_type=str(args.get("room_type", "kitchen")),
            zones=args.get("zones"),
            furniture=args.get("furniture"),
                objects=args.get("objects") or [],
            )
            if res.get("ok"):
                self._refresh_world_meta(wid, panel_path=res.get("panel_path"))
                g = res.get("world_graph") or {}
                art_fxs = [{"id": f["id"], "type": f["type"], "open_fraction": f["door_open_fraction"]} for f in g.get("fixtures", []) if f.get("articulated")][:16]
                return {
                    "ok": True,
                    "world_id": wid,
                    "from_scratch": True,
                    "num_fixtures": g.get("num_fixtures"),
                    "objects": g.get("objects"),
                    "articulated_fixtures_sample": art_fxs,
                    "panel_path": res.get("panel_path"),
                    "_image_b64": res.get("_image_b64", ""),
                }
            return res

        if name == "rc_create_world":
            wid = str(args.get("world_id") or f"kitchen_{len(self.worlds) + 1:02d}")
            wdir = str(self.session_dir / wid)
            res = rc_create_world(
                world_id=wid,
                work_dir=wdir,
                task=str(args.get("task", "PickPlaceCounterToSink")),
                layout_id=int(args.get("layout_id", -1)),
                style_id=int(args.get("style_id", -1)),
                seed=int(args.get("seed", 42 + len(self.worlds))),
                obj_registries=str(args.get("obj_registries", "objaverse,lightwheel")),
                width=384,
                height=288,
            )
            if res.get("ok"):
                self._refresh_world_meta(wid, panel_path=res.get("panel_path"))
                # Slim down graph returned to LLM to keep tokens fast
                g = res.get("world_graph") or {}
                art_fxs = [{"id": f["id"], "type": f["type"], "open_fraction": f["door_open_fraction"]} for f in g.get("fixtures", []) if f.get("articulated")][:16]
                return {
                    "ok": True,
                    "world_id": wid,
                    "task": g.get("task"),
                    "task_language": g.get("task_language"),
                    "layout_id": g.get("layout_id"),
                    "style_id": g.get("style_id"),
                    "num_fixtures": g.get("num_fixtures"),
                    "objects": g.get("objects"),
                    "articulated_fixtures_sample": art_fxs,
                    "panel_path": res.get("panel_path"),
                    "_image_b64": res.get("_image_b64", ""),
                }
            return res

        if name == "rc_switch_world":
            wid = str(args["world_id"])
            if wid not in self.worlds:
                return {"ok": False, "error": f"Unknown world_id '{wid}'. Available: {list(self.worlds.keys())}"}
            obs = rc_observe(wid, tag="switch")
            self._refresh_world_meta(wid, panel_path=obs.get("panel_path"))
            return {"ok": True, "active_world_id": wid, "panel_path": obs.get("panel_path"), "_image_b64": obs.get("_image_b64", "")}

        wid = self.active_world_id
        if not wid:
            return {"ok": False, "error": "当前还没有活跃厨房场景，请先调用 rc_create_world 创建。"}

        if name == "rc_get_world_graph":
            g_res = rc_get_world_graph(wid)
            if not g_res.get("ok"):
                return g_res
            g = g_res["world_graph"]
            art_fxs = [{"id": f["id"], "type": f["type"], "open_fraction": f["door_open_fraction"]} for f in g.get("fixtures", []) if f.get("articulated")][:24]
            return {
                "ok": True,
                "world_id": wid,
                "revision": g.get("revision"),
                "task": g.get("task"),
                "task_language": g.get("task_language"),
                "layout_id": g.get("layout_id"),
                "style_id": g.get("style_id"),
                "objects": g.get("objects"),
                "articulated_fixtures": art_fxs,
                "snapshots": g.get("snapshots"),
            }

        if name == "rc_move_object":
            res = rc_move_object(
                wid,
                object_id=str(args.get("object_id", "obj")),
                x=args.get("x"),
                y=args.get("y"),
                z=args.get("z"),
                dx=float(args.get("dx", 0.0)),
                dy=float(args.get("dy", 0.0)),
                dz=float(args.get("dz", 0.0)),
                relation=args.get("relation"),
                anchor_id=args.get("anchor_id"),
                distance_m=float(args.get("distance_m", 0.12)),
            )
            if res.get("ok"):
                obs = rc_observe(wid, tag="move")
                self._refresh_world_meta(wid, panel_path=obs.get("panel_path"))
                res["panel_path"] = obs.get("panel_path")
                if obs.get("_image_b64"):
                    res["_image_b64"] = obs["_image_b64"]
            return res

        if name == "rc_set_fixture_state":
            res = rc_set_fixture_state(wid, fixture_id=str(args["fixture_id"]), open_fraction=float(args.get("open_fraction", 0.75)))
            if res.get("ok"):
                obs = rc_observe(wid, tag="fixture")
                self._refresh_world_meta(wid, panel_path=obs.get("panel_path"))
                res["panel_path"] = obs.get("panel_path")
                if obs.get("_image_b64"):
                    res["_image_b64"] = obs["_image_b64"]
            return res

        if name == "rc_snapshot":
            res = rc_snapshot(wid, label=str(args["label"]))
            if res.get("ok"):
                self._refresh_world_meta(wid)
            return res

        if name == "rc_restore":
            res = rc_restore(wid, label=str(args["label"]))
            if res.get("ok"):
                obs = rc_observe(wid, tag="restore")
                self._refresh_world_meta(wid, panel_path=obs.get("panel_path"))
                res["panel_path"] = obs.get("panel_path")
                if obs.get("_image_b64"):
                    res["_image_b64"] = obs["_image_b64"]
            return res

        if name == "rc_diff_world":
            return rc_diff_world(wid, label_a=str(args["label_a"]), label_b=args.get("label_b"))

        if name == "rc_verify_6layer":
            res = rc_verify_6layer(
                wid,
                required_objects=args.get("required_objects"),
                required_fixtures=args.get("required_fixtures"),
                run_execution_check=bool(args.get("run_execution_check", False)),
            )
            self._refresh_world_meta(wid, verification=res)
            return res

        if name == "rc_insert_object":
            res = rc_insert_object(
                wid,
                category=str(args["category"]),
                object_id=args.get("object_id"),
                relation=str(args.get("relation", "left_of")),
                anchor_id=str(args.get("anchor_id", "obj")),
                distance_m=float(args.get("distance_m", 0.14)),
            )
            if res.get("ok"):
                obs = rc_observe(wid, tag="insert")
                self._refresh_world_meta(wid, panel_path=obs.get("panel_path"))
                res["panel_path"] = obs.get("panel_path")
                if obs.get("_image_b64"):
                    res["_image_b64"] = obs["_image_b64"]
            return res

        if name == "rc_replace_object":
            res = rc_replace_object(wid, object_id=str(args["object_id"]), new_category=str(args["new_category"]))
            if res.get("ok"):
                obs = rc_observe(wid, tag="replace")
                self._refresh_world_meta(wid, panel_path=obs.get("panel_path"))
                res["panel_path"] = obs.get("panel_path")
                if obs.get("_image_b64"):
                    res["_image_b64"] = obs["_image_b64"]
            return res

        if name == "rc_remove_object":
            res = rc_remove_object(wid, object_id=str(args["object_id"]))
            if res.get("ok"):
                obs = rc_observe(wid, tag="remove")
                self._refresh_world_meta(wid, panel_path=obs.get("panel_path"))
                res["panel_path"] = obs.get("panel_path")
                if obs.get("_image_b64"):
                    res["_image_b64"] = obs["_image_b64"]
            return res

        if name == "rc_change_style":
            res = rc_change_style(wid, style_id=int(args["style_id"]))
            if res.get("ok"):
                obs = rc_observe(wid, tag="style")
                self._refresh_world_meta(wid, panel_path=obs.get("panel_path"))
                res["panel_path"] = obs.get("panel_path")
                if obs.get("_image_b64"):
                    res["_image_b64"] = obs["_image_b64"]
            return res

        if name == "rc_apply_rules":
            res = rc_apply_rules(wid, rule_spec=args.get("rule_spec") or {}, auto_solve=bool(args.get("auto_solve", True)))
            obs = rc_observe(wid, tag="rules")
            self._refresh_world_meta(wid, panel_path=obs.get("panel_path"))
            res["panel_path"] = obs.get("panel_path")
            if obs.get("_image_b64"):
                res["_image_b64"] = obs["_image_b64"]
            return res

        if name == "rc_repair_world":
            res = rc_repair_world(wid, edge_margin_m=float(args.get("edge_margin_m", 0.06)), min_clearance_m=float(args.get("min_clearance_m", 0.055)))
            obs = rc_observe(wid, tag="repaired")
            self._refresh_world_meta(wid, panel_path=obs.get("panel_path"))
            res["panel_path"] = obs.get("panel_path")
            if obs.get("_image_b64"):
                res["_image_b64"] = obs["_image_b64"]
            return res

        if name == "rc_set_physics":
            return rc_set_physics(wid, target_id=str(args["target_id"]), mass_kg=args.get("mass_kg"), friction=args.get("friction"), damping=args.get("damping"))

        if name == "rc_set_lighting":
            res = rc_set_lighting(wid, intensity=args.get("intensity"), ambient=args.get("ambient"), color_rgb=args.get("color_rgb"), light_pos_offset=args.get("light_pos_offset"))
            if res.get("ok"):
                obs = rc_observe(wid, tag="lighting")
                self._refresh_world_meta(wid, panel_path=obs.get("panel_path"))
                res["panel_path"] = obs.get("panel_path")
                if obs.get("_image_b64"):
                    res["_image_b64"] = obs["_image_b64"]
            return res

        if name == "rc_define_task":
            return rc_define_task(wid, goals=args.get("goals") or [], language=str(args.get("language", "")))

        if name == "rc_search_assets":
            return rc_search_assets(query=str(args.get("query", "")), room_type=str(args.get("room_type", "")), source=str(args.get("source", "")), kind=str(args.get("kind", "")), limit=int(args.get("limit", 25)))

        if name == "rc_add_furniture":
            return rc_add_furniture(wid, furniture_type=str(args["furniture_type"]), name=args.get("name"), x=float(args["x"]), y=float(args["y"]), yaw_deg=float(args.get("yaw_deg", 0.0)), wood_style=str(args.get("wood_style", "oak")))

        if name == "rc_check_task":
            return rc_check_task(wid)

        if name == "rc_collect_data":
            out_dir = str(self.session_dir / wid / str(args.get("out_subdir", "lerobot_exact")))
            res = rc_collect_from_world(wid, out_dir=out_dir, restore_after=True)
            if res.get("ok"):
                self._refresh_world_meta(wid)
            return res

        return {"ok": False, "error": f"Unknown tool: {name}"}

    def run_chat_turn(self, user_text: str, backend: Optional[str] = None) -> None:
        with self.lock:
            if self.busy:
                return
            self.busy = True
            if backend:
                self.backend = backend
            self.status_text = f"EUA 3.1 ({self.backend}) 正在思考并操作物理世界..."
            self.chat_history.append({"role": "user", "text": user_text, "ts": time.strftime("%H:%M:%S")})
            ctx_note = f"[当前活跃厨房: {self.active_world_id or '无'}; 已有场景: {list(self.worlds.keys())}]\n{user_text}"
            self.llm_messages.append({"role": "user", "content": ctx_note})

        try:
            final_reply = ""
            for step in range(1, 13):
                with self.lock:
                    self.status_text = f"EUA 3.1 第 {step} 步推理中..."
                    msgs_snap = list(self.llm_messages)
                resp = _call_llm(msgs_snap, self.backend)
                choice = resp["choices"][0]["message"]
                content = (choice.get("content") or "").strip()
                tool_calls = choice.get("tool_calls") or []
                with self.lock:
                    self.llm_messages.append(choice)
                if not tool_calls:
                    final_reply = content or "操作已完成。"
                    break

                pending_imgs = []
                for tc in tool_calls:
                    fn_name = tc["function"]["name"]
                    raw_args = tc["function"].get("arguments") or "{}"
                    try:
                        fn_args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                    except Exception:
                        fn_args = {}
                    with self.lock:
                        self.status_text = f"正在执行 {fn_name}..."
                    res = self.execute_studio_tool(fn_name, fn_args)
                    b64 = res.pop("_image_b64", None)
                    if b64:
                        pending_imgs.append((fn_name, b64))
                    self.add_log("result", f"{fn_name} -> ok={res.get('ok')}")
                    with self.lock:
                        self.llm_messages.append({
                            "role": "tool",
                            "tool_call_id": tc["id"],
                            "content": json.dumps(res, ensure_ascii=False),
                        })

                if pending_imgs:
                    # Attach only the latest rendered image from this turn to keep context lean
                    src_fn, b64 = pending_imgs[-1]
                    with self.lock:
                        self.llm_messages.append({
                            "role": "user",
                            "content": [
                                {"type": "text", "text": f"`{src_fn}` 实时渲染的三视角画面（左/右/手眼），请结合视觉状态继续或给出验收结论。"},
                                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                            ],
                        })

            with self.lock:
                self.chat_history.append({"role": "assistant", "text": final_reply or "已完成。", "ts": time.strftime("%H:%M:%S")})
                self.status_text = "就绪"
        except Exception as exc:
            err_msg = f"执行出错: {exc}"
            self.add_log("error", err_msg)
            with self.lock:
                self.chat_history.append({"role": "assistant", "text": err_msg, "ts": time.strftime("%H:%M:%S")})
                self.status_text = "出错 — 可重试"
        finally:
            with self.lock:
                self.busy = False

    def snapshot_state(self) -> Dict[str, Any]:
        with self.lock:
            active = self.worlds.get(self.active_world_id) if self.active_world_id else None
            scenes_list = []
            for wid, w in self.worlds.items():
                v = w.get("verification") or {}
                scenes_list.append({
                    "world_id": wid,
                    "task": w.get("task", ""),
                    "task_language": w.get("task_language", ""),
                    "layout_id": w.get("layout_id", -1),
                    "style_id": w.get("style_id", -1),
                    "revision": w.get("revision", 0),
                    "num_fixtures": w.get("num_fixtures", 0),
                    "num_objects": w.get("num_objects", 0),
                    "verified": bool(v.get("ok")),
                    "active": wid == self.active_world_id,
                })
            active_objects = []
            active_art_fixtures = []
            active_snapshots = []
            active_ver = None
            if active:
                g = active.get("world_graph") or {}
                active_objects = g.get("objects", [])
                active_art_fixtures = [f for f in g.get("fixtures", []) if f.get("articulated")][:24]
                active_snapshots = g.get("snapshots", [])
                active_ver = active.get("verification")
            return {
                "ok": True,
                "busy": self.busy,
                "backend": self.backend,
                "status_text": self.status_text,
                "active_world_id": self.active_world_id,
                "image_version": self.image_version,
                "scenes": scenes_list,
                "active_objects": active_objects,
                "active_art_fixtures": active_art_fixtures,
                "active_snapshots": active_snapshots,
                "active_verification": active_ver,
                "chat_history": self.chat_history[-40:],
                "logs": self.logs[-40:],
            }


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>EUA 3.1 实时交互具身世界工作台</title>
<style>
  :root {
    --bg: #0f131a; --panel: #171d27; --card: #1f2735; --border: #2c374b;
    --text: #e8eef8; --muted: #93a3bc; --accent: #4f8cff; --ok: #2ecc71; --warn: #f39c12; --err: #e74c3c;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: "PingFang SC", "Microsoft YaHei", "Segoe UI", sans-serif; background: var(--bg); color: var(--text); height: 100vh; display: flex; flex-direction: column; overflow: hidden; }
  header { height: 50px; background: var(--panel); border-bottom: 1px solid var(--border); display: flex; align-items: center; justify-content: space-between; padding: 0 16px; }
  .brand { font-weight: 700; font-size: 15px; display: flex; align-items: center; gap: 10px; }
  .pill { font-size: 12px; padding: 3px 9px; border-radius: 999px; background: #1c2c4a; color: #8cb8ff; border: 1px solid #2c4675; }
  .pill.busy { background: #3b2a12; color: #f6b952; border-color: #6b4c1d; }
  .main { flex: 1; display: grid; grid-template-columns: 290px 1fr 370px; overflow: hidden; }
  .col { display: flex; flex-direction: column; overflow: hidden; border-right: 1px solid var(--border); }
  .col:last-child { border-right: none; }
  .sec-title { padding: 10px 12px; font-size: 12px; font-weight: 600; color: var(--muted); text-transform: uppercase; letter-spacing: 0.5px; border-bottom: 1px solid var(--border); background: var(--panel); display: flex; justify-content: space-between; align-items: center; }
  .scroll { flex: 1; overflow-y: auto; padding: 10px; }
  .scene-card { background: var(--card); border: 1px solid var(--border); border-radius: 8px; padding: 9px 10px; margin-bottom: 8px; cursor: pointer; transition: 0.15s; }
  .scene-card:hover { border-color: var(--accent); }
  .scene-card.active { border-color: var(--accent); background: #212e45; }
  .scene-id { font-weight: 600; font-size: 13px; display: flex; justify-content: space-between; align-items: center; }
  .scene-meta { font-size: 11px; color: var(--muted); margin-top: 3px; line-height: 1.4; }
  .badge { font-size: 10px; padding: 2px 6px; border-radius: 4px; font-weight: 600; }
  .badge.ok { background: rgba(46,204,113,0.18); color: var(--ok); }
  .badge.pending { background: rgba(243,156,18,0.18); color: var(--warn); }
  .canvas-wrap { flex: 1; display: flex; flex-direction: column; background: #0a0d12; padding: 12px; overflow: hidden; }
  .viewport { flex: 1; display: flex; align-items: center; justify-content: center; border: 1px solid var(--border); border-radius: 8px; background: #07090d; overflow: hidden; position: relative; }
  .viewport img { max-width: 100%; max-height: 100%; object-fit: contain; }
  .empty-hint { color: var(--muted); text-align: center; padding: 30px; font-size: 14px; line-height: 1.8; }
  .toolbar { display: flex; gap: 8px; flex-wrap: wrap; margin-top: 10px; }
  button { background: var(--card); color: var(--text); border: 1px solid var(--border); border-radius: 6px; padding: 6px 11px; font-size: 12px; cursor: pointer; }
  button:hover { border-color: var(--accent); background: #263145; }
  button.primary { background: var(--accent); border-color: var(--accent); color: #fff; font-weight: 600; }
  button.primary:hover { background: #3b78eb; }
  button:disabled { opacity: 0.45; cursor: not-allowed; }
  .gates { display: flex; gap: 6px; flex-wrap: wrap; margin-top: 8px; }
  .gate { font-size: 11px; padding: 3px 7px; border-radius: 5px; background: var(--card); border: 1px solid var(--border); color: var(--muted); }
  .gate.pass { border-color: var(--ok); color: var(--ok); background: rgba(46,204,113,0.1); }
  .obj-row { background: var(--card); border: 1px solid var(--border); border-radius: 6px; padding: 7px 8px; margin-bottom: 6px; font-size: 12px; }
  .obj-btns { display: flex; gap: 4px; margin-top: 5px; flex-wrap: wrap; }
  .obj-btns button { padding: 3px 6px; font-size: 11px; }
  .chat-msg { margin-bottom: 10px; padding: 9px 11px; border-radius: 8px; font-size: 13px; line-height: 1.55; white-space: pre-wrap; word-break: break-word; }
  .chat-msg.user { background: #1e3357; border: 1px solid #2e4d82; margin-left: 18px; }
  .chat-msg.assistant { background: var(--card); border: 1px solid var(--border); margin-right: 12px; }
  .chat-input-area { padding: 10px; border-top: 1px solid var(--border); background: var(--panel); }
  textarea { width: 100%; background: var(--bg); color: var(--text); border: 1px solid var(--border); border-radius: 6px; padding: 8px; font-size: 13px; font-family: inherit; resize: none; height: 64px; }
  .chat-actions { display: flex; justify-content: space-between; align-items: center; margin-top: 7px; gap: 6px; }
  select { background: var(--card); color: var(--text); border: 1px solid var(--border); border-radius: 6px; padding: 5px 8px; font-size: 12px; }
  .log-box { height: 115px; overflow-y: auto; background: #0c0f15; border-top: 1px solid var(--border); padding: 6px 10px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 11px; color: #9db0ce; }
  .presets { display: flex; gap: 5px; flex-wrap: wrap; margin-bottom: 7px; }
  .presets button { font-size: 11px; padding: 3px 7px; background: #1a2230; color: #a7bfe8; }
</style>
</head>
<body>
<header>
  <div class="brand">
    <span>EUA 3.1 实时交互具身世界工作台</span>
    <span class="pill" id="statusPill">连接中...</span>
  </div>
  <div style="display:flex;align-items:center;gap:10px;font-size:12px;color:var(--muted);">
    <span>RoboCasa 1.0.1 · 4,026 厨房 · 71,677 资产</span>
    <select id="backendSel">
      <option value="gpt56">GPT-5.6-Terra (云端视觉+工具)</option>
      <option value="local_qwen">Thor 本地 Qwen 27B</option>
    </select>
  </div>
</header>

<div class="main">
  <!-- Left: Scene Queue & Live World Graph -->
  <div class="col">
    <div class="sec-title"><span>已生成场景队列（点击切换）</span><span id="sceneCount">0</span></div>
    <div class="scroll" style="max-height:42%;border-bottom:1px solid var(--border);" id="sceneList"></div>
    <div class="sec-title"><span>实时可编辑物体与关节</span></div>
    <div class="scroll" id="inspectorList"></div>
  </div>

  <!-- Center: Live 3-View MuJoCo Render & Controls -->
  <div class="col">
    <div class="sec-title">
      <span id="viewTitle">实时 MuJoCo 三视角（左 / 右 / 手眼）</span>
      <span id="revBadge"></span>
    </div>
    <div class="canvas-wrap">
      <div class="viewport" id="viewport">
        <div class="empty-hint">
          在右侧输入一句话，例如：<br/>
          <b>“帮我连续生成 2 个不同风格的厨房水槽抓放场景，并完成验收”</b><br/>
          场景会一个一个出现在左侧，并在这里实时渲染与编辑。
        </div>
      </div>
      <div class="gates" id="gatesRow"></div>
      <div class="toolbar">
        <button onclick="quickVerify()">🔍 G1–G5 六层验收</button>
        <button onclick="quickSnapshot()">📸 保存快照</button>
        <button onclick="quickRestoreInit()">↩️ 回滚到初始</button>
        <button class="primary" onclick="quickCollect()">🤖 同场景采集 LeRobot v2.1</button>
      </div>
    </div>
    <div class="log-box" id="logBox"></div>
  </div>

  <!-- Right: Persistent Multi-Turn Chat -->
  <div class="col">
    <div class="sec-title"><span>EUA 3.1 连续自然语言对话</span></div>
    <div class="scroll" id="chatBox"></div>
    <div class="chat-input-area">
      <div class="presets">
        <button onclick="usePreset('从零空白地板帮我自主设计一间 4.2m x 3.6m 的全新 L 型现代厨房（不要用预设模板）：北墙依次放台面、水槽、台面、灶台、台面，上方配吊柜和微波炉，加一台咖啡机；西墙放双开门冰箱和台面；中间加一个 1.5m 岛台；台面上放苹果和马克杯，最后完成 G1-G5 验收')">从 0 设计全新厨房</button>
        <button onclick="usePreset('帮我连续生成 2 个不同风格的厨房水槽抓放场景，并逐个完成 G1-G5 验收')">逐个生成 2 套厨房</button>
        <button onclick="usePreset('在当前厨房把目标物体往左移 6 厘米，并把一个吊柜门打开到 75%，然后重新验收')">左移物体+开柜门</button>
        <button onclick="usePreset('在当前厨房目标物体左侧 14 厘米处动态插入一个马克杯 (mug)，并把装修风格换成 style_id=8，保持原有物体位置不变')">插入马克杯+换风格</button>
        <button onclick="usePreset('把当前厨房的 obj 替换成一个苹果 (apple) 并重新验收')">替换成苹果</button>
        <button onclick="usePreset('回滚到 init 快照并检查差异')">回滚到初始</button>
        <button onclick="usePreset('就在当前这个修改后的厨房上直接采集一条 LeRobot v2.1 轨迹')">同场景采数</button>
      </div>
      <textarea id="chatInput" placeholder="输入一句话：生成新场景、连续生成多套场景，或实时修改当前厨房...（Enter 发送）"></textarea>
      <div class="chat-actions">
        <span style="font-size:11px;color:var(--muted);" id="activeHint">当前世界: 无</span>
        <button class="primary" id="sendBtn" onclick="sendChat()">发送给 EUA 3.1</button>
      </div>
    </div>
  </div>
</div>

<script>
let lastImgVer = -1;
let lastActiveWid = null;

function usePreset(t) { document.getElementById('chatInput').value = t; }

async function postJSON(url, body) {
  const r = await fetch(url, { method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body || {}) });
  return await r.json();
}

async function sendChat() {
  const inp = document.getElementById('chatInput');
  const text = inp.value.trim();
  if (!text) return;
  inp.value = '';
  const backend = document.getElementById('backendSel').value;
  await postJSON('/api/chat', { text, backend });
  pollState();
}

document.getElementById('chatInput').addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); sendChat(); }
});

async function switchScene(wid) { await postJSON('/api/quick/switch', { world_id: wid }); pollState(); }
async function nudgeObj(oid, dx, dy) { await postJSON('/api/quick/move', { object_id: oid, dx, dy }); pollState(); }
async function setDoor(fid, frac) { await postJSON('/api/quick/fixture', { fixture_id: fid, open_fraction: frac }); pollState(); }
async function quickVerify() { await postJSON('/api/quick/verify', {}); pollState(); }
async function quickSnapshot() {
  const label = 'snap_' + Date.now().toString().slice(-4);
  await postJSON('/api/quick/snapshot', { label });
  pollState();
}
async function quickRestoreInit() { await postJSON('/api/quick/restore', { label: 'init' }); pollState(); }
async function quickCollect() {
  if (!confirm('在当前精确厨房场景执行移动操作采集并导出 LeRobot v2.1？（约需 25–40 秒）')) return;
  await postJSON('/api/quick/collect', {});
  pollState();
}

async function pollState() {
  try {
    const r = await fetch('/api/state');
    const st = await r.json();
    const pill = document.getElementById('statusPill');
    pill.textContent = st.status_text || '就绪';
    pill.className = 'pill' + (st.busy ? ' busy' : '');
    document.getElementById('sendBtn').disabled = st.busy;
    document.getElementById('sceneCount').textContent = st.scenes.length;
    document.getElementById('activeHint').textContent = '当前世界: ' + (st.active_world_id || '无');

    // Scene queue
    const sl = document.getElementById('sceneList');
    sl.innerHTML = st.scenes.length ? st.scenes.map(s => `
      <div class="scene-card ${s.active ? 'active' : ''}" onclick="switchScene('${s.world_id}')">
        <div class="scene-id">
          <span>${s.world_id} (rev ${s.revision})</span>
          <span class="badge ${s.verified ? 'ok' : 'pending'}">${s.verified ? 'G1-G5 PASS' : '待验收'}</span>
        </div>
        <div class="scene-meta">${s.task} · L${s.layout_id} S${s.style_id} · ${s.num_fixtures}设施/${s.num_objects}物体<br/>${s.task_language}</div>
      </div>
    `).join('') : '<div style="color:var(--muted);font-size:12px;padding:8px;">暂无场景</div>';

    // Inspector
    const ins = document.getElementById('inspectorList');
    let insHtml = '';
    for (const o of (st.active_objects || [])) {
      const p = (o.position || []).map(v => v.toFixed(3)).join(', ');
      insHtml += `<div class="obj-row"><b>物体: ${o.id}</b> <span style="color:var(--muted);">[${p}]</span>
        <div class="obj-btns">
          <button onclick="nudgeObj('${o.id}', -0.05, 0)">X-5cm</button>
          <button onclick="nudgeObj('${o.id}', 0.05, 0)">X+5cm</button>
          <button onclick="nudgeObj('${o.id}', 0, -0.05)">Y-5cm</button>
          <button onclick="nudgeObj('${o.id}', 0, 0.05)">Y+5cm</button>
        </div></div>`;
    }
    for (const f of (st.active_art_fixtures || []).slice(0, 10)) {
      const pct = f.door_open_fraction != null ? Math.round(f.door_open_fraction * 100) + '%' : '-';
      insHtml += `<div class="obj-row"><b>关节: ${f.id}</b> <span style="color:var(--muted);">(${f.type}, 开度 ${pct})</span>
        <div class="obj-btns">
          <button onclick="setDoor('${f.id}', 0.0)">关闭 0%</button>
          <button onclick="setDoor('${f.id}', 0.5)">半开 50%</button>
          <button onclick="setDoor('${f.id}', 0.85)">打开 85%</button>
        </div></div>`;
    }
    ins.innerHTML = insHtml || '<div style="color:var(--muted);font-size:12px;padding:8px;">选中或创建厨房后显示可编辑物体与关节</div>';

    // Live image
    if (st.active_world_id && (st.image_version !== lastImgVer || st.active_world_id !== lastActiveWid)) {
      lastImgVer = st.image_version;
      lastActiveWid = st.active_world_id;
      document.getElementById('viewport').innerHTML = `<img src="/api/render?wid=${encodeURIComponent(st.active_world_id)}&v=${st.image_version}" />`;
      document.getElementById('viewTitle').textContent = `实时三视角 · ${st.active_world_id}`;
    }

    // G1-G6 gates
    const v = st.active_verification;
    const gr = document.getElementById('gatesRow');
    if (v) {
      const items = [
        ['G1 语义', v.semantic_valid], ['G2 空间', v.spatial_valid],
        ['G3 物理', v.physics_valid], ['G4 关节功能', v.functional_valid],
        ['G5 可达', v.reachable], ['G6 采集成功', v.execution_success],
      ];
      gr.innerHTML = items.map(([k, ok]) => `<span class="gate ${ok ? 'pass' : ''}">${ok ? '✓' : '·'} ${k}</span>`).join('');
    } else {
      gr.innerHTML = '';
    }

    // Chat
    const cb = document.getElementById('chatBox');
    const prevLen = cb.dataset.len || '0';
    if (String(st.chat_history.length) !== prevLen) {
      cb.dataset.len = String(st.chat_history.length);
      cb.innerHTML = st.chat_history.map(m => `<div class="chat-msg ${m.role}">${m.text.replace(/</g,'&lt;')}</div>`).join('');
      cb.scrollTop = cb.scrollHeight;
    }

    // Logs
    const lb = document.getElementById('logBox');
    lb.innerHTML = st.logs.map(l => `<div>[${l.ts}] <b>${l.kind}</b> ${l.text.replace(/</g,'&lt;')}</div>`).join('');
    lb.scrollTop = lb.scrollHeight;
  } catch (e) {}
}

setInterval(pollState, 1200);
pollState();
</script>

<div id="freecamBar" style="position:fixed;right:18px;bottom:18px;z-index:99;background:#161b26ee;border:1px solid #303a4d;border-radius:12px;padding:12px 14px;color:#e6edf3;font-family:system-ui;width:300px;box-shadow:0 8px 24px #0008;">
  <div style="font-weight:600;font-size:13px;margin-bottom:8px;display:flex;justify-content:space-between;align-items:center;">
    <span>🎥 3D 自由视角控制</span>
    <button onclick="openNativeMujoco()" style="background:#238636;color:#fff;border:none;border-radius:6px;padding:3px 8px;font-size:11px;cursor:pointer;">Thor 原生漫游</button>
  </div>
  <div style="font-size:11px;display:grid;gap:6px;">
    <label>水平旋转 (Azimuth): <span id="azVal">45</span>° <input id="azSlider" type="range" min="0" max="360" value="45" oninput="updateFreeCam()" style="width:100%;"></label>
    <label>俯仰角 (Elevation): <span id="elVal">-28</span>° <input id="elSlider" type="range" min="-82" max="-8" value="-28" oninput="updateFreeCam()" style="width:100%;"></label>
    <label>缩放距离 (Zoom): <span id="distVal">3.4</span>m <input id="distSlider" type="range" min="1.2" max="5.8" step="0.1" value="3.4" oninput="updateFreeCam()" style="width:100%;"></label>
  </div>
  <div style="display:flex;gap:4px;margin-top:8px;flex-wrap:wrap;">
    <button onclick="setCamPreset(45,-28,3.6)" style="flex:1;background:#21262d;color:#c9d1d9;border:1px solid #30363d;border-radius:5px;padding:3px;font-size:11px;cursor:pointer;">全景</button>
    <button onclick="setCamPreset(135,-24,3.2)" style="flex:1;background:#21262d;color:#c9d1d9;border:1px solid #30363d;border-radius:5px;padding:3px;font-size:11px;cursor:pointer;">沙发角</button>
    <button onclick="setCamPreset(225,-22,2.8)" style="flex:1;background:#21262d;color:#c9d1d9;border:1px solid #30363d;border-radius:5px;padding:3px;font-size:11px;cursor:pointer;">书架角</button>
    <button onclick="setCamPreset(90,-80,4.6)" style="flex:1;background:#21262d;color:#c9d1d9;border:1px solid #30363d;border-radius:5px;padding:3px;font-size:11px;cursor:pointer;">俯视图</button>
  </div>
  <img id="freeCamImg" style="display:none;width:100%;border-radius:8px;margin-top:8px;border:1px solid #30363d;"/>
</div>
<script>
let _fcTimer = null;
function setCamPreset(az, el, dist){
  document.getElementById('azSlider').value = az;
  document.getElementById('elSlider').value = el;
  document.getElementById('distSlider').value = dist;
  updateFreeCam();
}
function updateFreeCam(){
  const az = document.getElementById('azSlider').value;
  const el = document.getElementById('elSlider').value;
  const dist = document.getElementById('distSlider').value;
  document.getElementById('azVal').textContent = az;
  document.getElementById('elVal').textContent = el;
  document.getElementById('distVal').textContent = dist;
  clearTimeout(_fcTimer);
  _fcTimer = setTimeout(async () => {
    const r = await fetch('/api/free_cam', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({azimuth_deg: +az, elevation_deg: +el, distance_m: +dist})});
    const j = await r.json();
    if(j.ok && j._image_b64){
      const img = document.getElementById('freeCamImg');
      img.src = 'data:image/jpeg;base64,' + j._image_b64;
      img.style.display = 'block';
    }
  }, 60);
}
async function openNativeMujoco(){
  const r = await fetch('/api/open_mujoco', {method:'POST', headers:{'Content-Type':'application/json'}, body: '{}'});
  const j = await r.json();
  alert(j.ok ? '已在 Thor 桌面 (:1) 打开原生 MuJoCo 360° 自由漫游窗口！' : ('启动失败: ' + (j.error || '')));
}
</script>
</body>
</html>
"""


def make_handler(st: StudioState):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _send_json(self, code: int, obj: Any):
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            parsed = urlparse(self.path)
            if parsed.path in ("/", "/index.html"):
                raw = HTML_PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            if parsed.path == "/api/state":
                self._send_json(200, st.snapshot_state())
                return
            if parsed.path == "/api/render":
                qs = parse_qs(parsed.query)
                wid = (qs.get("wid") or [st.active_world_id or ""])[0]
                with st.lock:
                    p = (st.worlds.get(wid) or {}).get("panel_path", "")
                if p and Path(p).exists():
                    raw = Path(p).read_bytes()
                    self.send_response(200)
                    self.send_header("Content-Type", "image/png")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                else:
                    self.send_response(404)
                    self.end_headers()
                return
            self._send_json(404, {"ok": False, "error": "not found"})

        def do_POST(self):
            clen = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(clen) if clen > 0 else b"{}"
            try:
                data = json.loads(body.decode("utf-8"))
            except Exception:
                data = {}

            if self.path == "/api/free_cam":
                wid = data.get("world_id") or session.active_world_id
                if not wid:
                    self._send_json(400, {"ok": False, "error": "No active world yet"})
                    return
                res = rc_render_free_cam(
                    wid,
                    azimuth_deg=float(data.get("azimuth_deg", 45.0)),
                    elevation_deg=float(data.get("elevation_deg", -28.0)),
                    distance_m=float(data.get("distance_m", 3.4)),
                    lookat=data.get("lookat"),
                    fovy=float(data.get("fovy", 58.0)),
                    width=int(data.get("width", 640)),
                    height=int(data.get("height", 420)),
                )
                self._send_json(200, res)
                return

            if self.path == "/api/open_mujoco":
                import subprocess as _sp
                wid = data.get("world_id") or session.active_world_id
                if not wid:
                    self._send_json(400, {"ok": False, "error": "No active world yet"})
                    return
                ex = rc_export_xml(wid)
                if not ex.get("ok"):
                    self._send_json(500, ex)
                    return
                env_x = os.environ.copy()
                env_x["DISPLAY"] = ":1"
                env_x["XAUTHORITY"] = "/run/user/2002/gdm/Xauthority"
                _sp.Popen(
                    ["/home/li/projects/robocasa-ws/.venv/bin/python", "/home/li/projects/agentic-robotics/scripts/linux/explore_room_mujoco.py", "--xml", ex["xml_path"]],
                    env=env_x,
                    stdout=_sp.DEVNULL,
                    stderr=_sp.DEVNULL,
                )
                self._send_json(200, {"ok": True, "xml_path": ex["xml_path"], "display": ":1"})
                return

            if self.path == "/api/chat":
                text = str(data.get("text", "")).strip()
                backend = data.get("backend")
                if not text:
                    self._send_json(400, {"ok": False, "error": "empty text"})
                    return
                threading.Thread(target=st.run_chat_turn, args=(text, backend), daemon=True).start()
                self._send_json(200, {"ok": True, "started": True})
                return

            quick_map = {
                "/api/quick/switch": "rc_switch_world",
                "/api/quick/move": "rc_move_object",
                "/api/quick/fixture": "rc_set_fixture_state",
                "/api/quick/snapshot": "rc_snapshot",
                "/api/quick/restore": "rc_restore",
                "/api/quick/verify": "rc_verify_6layer",
                "/api/quick/insert": "rc_insert_object",
                "/api/quick/replace": "rc_replace_object",
                "/api/quick/remove": "rc_remove_object",
                "/api/quick/style": "rc_change_style",
                "/api/quick/collect": "rc_collect_data",
            }
            if self.path in quick_map:
                tool_name = quick_map[self.path]
                def _run_q():
                    with st.lock:
                        st.busy = True
                        st.status_text = f"正在执行 {tool_name}..."
                    try:
                        res = st.execute_studio_tool(tool_name, data)
                        st.add_log("quick", f"{tool_name} -> ok={res.get('ok')}")
                    finally:
                        with st.lock:
                            st.busy = False
                            st.status_text = "就绪"
                threading.Thread(target=_run_q, daemon=True).start()
                self._send_json(200, {"ok": True, "started": tool_name})
                return

            self._send_json(404, {"ok": False, "error": "unknown endpoint"})

    return Handler


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8090)
    args = ap.parse_args()
    ensure_world_server()
    st = StudioState()
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(st))
    print(f"EUA31_STUDIO_LISTENING http://{args.host}:{args.port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
