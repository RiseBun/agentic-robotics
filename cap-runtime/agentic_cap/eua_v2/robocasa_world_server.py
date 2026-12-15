#!/usr/bin/env python3
"""Persistent RoboCasa World Server for EUA 3.1 (Agent-Editable Physical World).

Runs inside `/home/li/projects/robocasa-ws/.venv/bin/python` on `127.0.0.1:8125`.
Keeps live MuJoCo RoboCasa worlds in memory keyed by `world_id`, supporting:
  - create_world / list_worlds / close_world
  - get_world_graph (unified WorldSpec 3.0 JSON)
  - move_object (absolute, relative, or semantic relation left_of/right_of/front_of/behind)
  - set_fixture_state (open/close doors, drawers, microwave, fridge to exact fraction 0..1)
  - snapshot / restore / diff_world (exact MuJoCo state rollback & structured diff)
  - observe (live 3-view RGB PNG + base64 JPEG)
  - verify_6layer (independent G1-G6 verification report)
  - collect_from_world (collect verified LeRobot v2.1 demos on THIS EXACT edited world!)
"""
from __future__ import annotations

import argparse
import base64
import copy
import io
import json
import os
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

os.environ.setdefault("MUJOCO_GL", "egl")

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from room_compiler import CompositionalRoomSpec
from rule_engine import evaluate_rules, repair_objects_to_valid_surfaces, solve_rules
from task_verifier import evaluate_task_spec, set_live_lighting, set_live_physics, _resolve_fixture, _resolve_obj_pos
from furniture_library import compile_furniture_mjcf, get_room_preset, resolve_furniture_overlaps, find_collision_free_robot_spawn
from asset_catalog import search_catalog, resolve_gso_mjcf
from robocasa_data_collector import (
    CAMERAS,
    EpisodeRecorder,
    _base_R,
    _get_destination_pos,
    _hold_grip,
    _move_base_to_xy,
    _move_eef_to,
    export_lerobot_v21,
    run_pick_place_episode,
)


class LiveWorld:
    def __init__(
        self,
        world_id: str,
        task: str,
        robot: str,
        env: Any,
        obs: Dict[str, Any],
        layout_id: int,
        style_id: int,
        seed: int,
        obj_registries: Tuple[str, ...],
        work_dir: Path,
    ):
        self.world_id = world_id
        self.task = task
        self.robot = robot
        self.env = env
        self.obs = obs
        self.layout_id = layout_id
        self.style_id = style_id
        self.seed = seed
        self.obj_registries = list(obj_registries)
        self.work_dir = work_dir
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.revision = 0
        self.snapshots: Dict[str, Dict[str, Any]] = {}
        self.edit_history: List[Dict[str, Any]] = []
        self.last_verification: Optional[Dict[str, Any]] = None
        self.last_execution_ok: bool = False
        self.last_dataset_dir: str = ""
        self.custom_task_spec: Optional[Dict[str, Any]] = None
        self.custom_furniture_meta: Dict[str, Dict[str, Any]] = {}
        self.room_type: str = 'kitchen'
        self.room_overview_cam_tag: str = ''

    def _settle(self, steps: int = 8) -> None:
        zero = np.zeros(self.env.action_dim, dtype=np.float64)
        for _ in range(max(1, steps)):
            self.obs, _, _, _ = self.env.step(zero)

    def _get_object_pos(self, obj_name: str) -> Optional[List[float]]:
        obj = self.env.objects.get(obj_name)
        if obj is None:
            return None
        try:
            bid = self.env.sim.model.body_name2id(obj.root_body)
            return [round(float(v), 4) for v in self.env.sim.data.body_xpos[bid]]
        except Exception:
            return None

    def _get_fixture_door_fraction(self, fx_name: str, fx: Any) -> Optional[float]:
        try:
            st = fx.get_door_state(self.env)
            if isinstance(st, dict) and st:
                vals = [float(v) for v in st.values() if isinstance(v, (int, float))]
                if vals:
                    return round(float(np.mean(vals)), 4)
        except Exception:
            pass
        try:
            m = self.env.sim.model
            d = self.env.sim.data
            fracs = []
            for j in range(m.njnt):
                jname = m.joint_id2name(j) or ""
                if fx_name in jname and m.jnt_type[j] in (2, 3):
                    qadr = m.jnt_qposadr[j]
                    lo, hi = float(m.jnt_range[j][0]), float(m.jnt_range[j][1])
                    if hi > lo + 1e-6:
                        fracs.append(float((d.qpos[qadr] - lo) / (hi - lo)))
            if fracs:
                return round(float(np.mean(fracs)), 4)
        except Exception:
            pass
        return None

    def world_graph(self) -> Dict[str, Any]:
        ep_meta = self.env.get_ep_meta() if hasattr(self.env, "get_ep_meta") else {}
        fixtures: List[Dict[str, Any]] = []
        for fname, fx in getattr(self.env, "fixtures", {}).items():
            pos = getattr(fx, "pos", None)
            size = getattr(fx, "size", None)
            door_frac = self._get_fixture_door_fraction(fname, fx)
            fixtures.append({
                "id": str(fname),
                "type": fx.__class__.__name__,
                "position": [round(float(v), 4) for v in pos] if pos is not None else None,
                "size": [round(float(v), 4) for v in size] if size is not None else None,
                "door_open_fraction": door_frac,
                "articulated": door_frac is not None,
            })

        for cf_name, cf in self.custom_furniture_meta.items():
            fixtures.append({
                "id": str(cf_name),
                "type": f"CustomFurniture:{cf.get('type', 'furniture')}",
                "position": cf.get("pos"),
                "size": cf.get("size"),
                "yaw_deg": cf.get("yaw_deg", 0.0),
                "support_surfaces": cf.get("support_surfaces", {}),
                "door_open_fraction": None,
                "articulated": False,
            })

        objects: List[Dict[str, Any]] = []
        for oname, obj in getattr(self.env, "objects", {}).items():
            pos = self._get_object_pos(oname)
            objects.append({
                "id": str(oname),
                "category": getattr(obj, "name", str(oname)),
                "class": obj.__class__.__name__,
                "source": "robocasa_hybrid",
                "position": pos,
                "movable": True,
            })

        robot_state = {
            "robot": self.robot,
            "base_pos": [round(float(v), 4) for v in self.obs.get("robot0_base_pos", [0, 0, 0])],
            "eef_pos": [round(float(v), 4) for v in self.obs.get("robot0_eef_pos", [0, 0, 0])],
        }

        return {
            "schema": "world_spec.v3",
            "backend": "robocasa_1.0.1",
            "world_id": self.world_id,
            "revision": self.revision,
            "task": self.task,
            "task_language": ep_meta.get("lang", ""),
            "layout_id": int(getattr(self.env, "layout_id", -99)) if isinstance(getattr(self.env, "layout_id", -99), (int, np.integer)) else -99,
            "style_id": int(getattr(self.env, "style_id", self.style_id)),
            "seed": self.seed,
            "obj_registries": self.obj_registries,
            "robot": robot_state,
            "num_fixtures": len(fixtures),
            "num_objects": len(objects),
            "fixtures": fixtures,
            "objects": objects,
            "snapshots": sorted(self.snapshots.keys()),
            "edit_count": len(self.edit_history),
            "verification": self.last_verification,
        }

    def snapshot(self, label: str) -> Dict[str, Any]:
        state = self.env.sim.get_state()
        graph = self.world_graph()
        self.snapshots[label] = {
            "label": label,
            "revision": self.revision,
            "qpos": np.array(state.qpos, dtype=np.float64).copy(),
            "qvel": np.array(state.qvel, dtype=np.float64).copy(),
            "time": float(state.time),
            "graph": copy.deepcopy(graph),
        }
        return {"ok": True, "world_id": self.world_id, "label": label, "revision": self.revision}

    def restore(self, label: str) -> Dict[str, Any]:
        if label not in self.snapshots:
            return {"ok": False, "error": f"Snapshot '{label}' not found. Available: {sorted(self.snapshots.keys())}"}
        snap = self.snapshots[label]
        st = self.env.sim.get_state()
        st.qpos[:] = snap["qpos"]
        st.qvel[:] = snap["qvel"]
        st.time = snap["time"]
        self.env.sim.set_state(st)
        self.env.sim.forward()
        self._settle(2)
        self.revision += 1
        self.edit_history.append({"rev": self.revision, "op": "restore", "label": label})
        return {"ok": True, "world_id": self.world_id, "restored_label": label, "revision": self.revision}

    def diff_world(self, label_a: str, label_b: Optional[str] = None) -> Dict[str, Any]:
        if label_a not in self.snapshots:
            return {"ok": False, "error": f"Snapshot '{label_a}' not found"}
        ga = self.snapshots[label_a]["graph"]
        gb = self.snapshots[label_b]["graph"] if (label_b and label_b in self.snapshots) else self.world_graph()
        obj_a = {o["id"]: o["position"] for o in ga["objects"]}
        obj_b = {o["id"]: o["position"] for o in gb["objects"]}
        moved_objects = []
        for oid in sorted(set(obj_a) | set(obj_b)):
            pa, pb = obj_a.get(oid), obj_b.get(oid)
            if pa and pb:
                delta = [round(pb[i] - pa[i], 4) for i in range(3)]
                dist_mm = round(float(np.linalg.norm(delta)) * 1000.0, 2)
                if dist_mm > 1.0:
                    moved_objects.append({"id": oid, "from": pa, "to": pb, "delta_m": delta, "dist_mm": dist_mm})
        fx_a = {f["id"]: f["door_open_fraction"] for f in ga["fixtures"]}
        fx_b = {f["id"]: f["door_open_fraction"] for f in gb["fixtures"]}
        changed_fixtures = []
        for fid in sorted(set(fx_a) | set(fx_b)):
            va, vb = fx_a.get(fid), fx_b.get(fid)
            if va is not None and vb is not None and abs(vb - va) > 0.01:
                changed_fixtures.append({"id": fid, "from_fraction": va, "to_fraction": vb, "delta": round(vb - va, 4)})
        return {
            "ok": True,
            "world_id": self.world_id,
            "from": label_a,
            "to": label_b or "current",
            "moved_objects": moved_objects,
            "changed_fixtures": changed_fixtures,
        }

    def move_object(
        self,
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
        settle_steps: int = 10,
    ) -> Dict[str, Any]:
        if object_id not in self.env.objects:
            return {"ok": False, "error": f"Object '{object_id}' not found. Available: {list(self.env.objects.keys())}"}
        obj = self.env.objects[object_id]
        jname = obj.joints[0] if getattr(obj, "joints", None) else None
        if not jname:
            return {"ok": False, "error": f"Object '{object_id}' has no freejoint"}

        qpos = np.array(self.env.sim.data.get_joint_qpos(jname), dtype=np.float64).copy()
        old_pos = qpos[:3].copy()

        if relation and anchor_id:
            apos = self._get_object_pos(anchor_id)
            if apos is None and anchor_id in self.env.fixtures:
                apos = list(self.env.fixtures[anchor_id].pos)
            if apos is None:
                return {"ok": False, "error": f"Anchor '{anchor_id}' not found"}
            R = _base_R(self.obs)
            dir_b = {
                "left_of": np.array([0.0, 1.0, 0.0]),
                "right_of": np.array([0.0, -1.0, 0.0]),
                "behind": np.array([1.0, 0.0, 0.0]),
                "front_of": np.array([-1.0, 0.0, 0.0]),
                "in_front_of": np.array([-1.0, 0.0, 0.0]),
            }.get(relation)
            if dir_b is None:
                return {"ok": False, "error": f"Unsupported relation '{relation}'"}
            offset_w = R @ (dir_b * float(distance_m))
            new_pos = np.array([apos[0] + offset_w[0], apos[1] + offset_w[1], old_pos[2] + dz], dtype=np.float64)
        else:
            new_pos = np.array([
                float(x) if x is not None else old_pos[0] + float(dx),
                float(y) if y is not None else old_pos[1] + float(dy),
                float(z) if z is not None else old_pos[2] + float(dz),
            ], dtype=np.float64)

        qpos[:3] = new_pos
        self.env.sim.data.set_joint_qpos(jname, qpos)
        self.env.sim.data.set_joint_qvel(jname, np.zeros(6, dtype=np.float64))
        self.env.sim.forward()
        self._settle(settle_steps)

        final_pos = self._get_object_pos(object_id)
        self.revision += 1
        self.edit_history.append({
            "rev": self.revision,
            "op": "move_object",
            "object_id": object_id,
            "old_pos": [round(float(v), 4) for v in old_pos],
            "target_pos": [round(float(v), 4) for v in new_pos],
            "final_pos": final_pos,
            "relation": relation,
            "anchor_id": anchor_id,
        })
        return {
            "ok": True,
            "world_id": self.world_id,
            "revision": self.revision,
            "object_id": object_id,
            "old_pos": [round(float(v), 4) for v in old_pos],
            "final_pos": final_pos,
            "settled_drift_mm": round(float(np.linalg.norm(np.array(final_pos) - new_pos)) * 1000.0, 2) if final_pos else None,
        }

    def set_fixture_state(self, fixture_id: str, open_fraction: float = 0.75, settle_steps: int = 8) -> Dict[str, Any]:
        fx = self.env.fixtures.get(fixture_id)
        resolved_id = fixture_id
        if fx is None:
            matches = [k for k in self.env.fixtures if fixture_id.lower() in k.lower()]
            if len(matches) == 1:
                resolved_id = matches[0]
                fx = self.env.fixtures[resolved_id]
            elif matches:
                art = [k for k in matches if self._get_fixture_door_fraction(k, self.env.fixtures[k]) is not None]
                resolved_id = art[0] if art else matches[0]
                fx = self.env.fixtures[resolved_id]
        if fx is None:
            return {"ok": False, "error": f"Fixture '{fixture_id}' not found"}

        frac = float(np.clip(open_fraction, 0.0, 1.0))
        before = self._get_fixture_door_fraction(resolved_id, fx)
        applied = False
        if hasattr(fx, "set_door_state"):
            try:
                fx.set_door_state(min=frac, max=frac, env=self.env, rng=np.random.default_rng(0))
                applied = True
            except Exception:
                pass
        if not applied:
            m = self.env.sim.model
            d = self.env.sim.data
            for j in range(m.njnt):
                jname = m.joint_id2name(j) or ""
                if resolved_id in jname and m.jnt_type[j] in (2, 3):
                    qadr = m.jnt_qposadr[j]
                    lo, hi = float(m.jnt_range[j][0]), float(m.jnt_range[j][1])
                    if hi > lo + 1e-6:
                        d.qpos[qadr] = lo + frac * (hi - lo)
                        applied = True
        if not applied:
            return {"ok": False, "error": f"Fixture '{resolved_id}' has no controllable door/drawer joints"}

        self.env.sim.forward()
        self._settle(settle_steps)
        after = self._get_fixture_door_fraction(resolved_id, fx)
        self.revision += 1
        self.edit_history.append({
            "rev": self.revision,
            "op": "set_fixture_state",
            "fixture_id": resolved_id,
            "requested_fraction": frac,
            "before": before,
            "after": after,
        })
        return {
            "ok": True,
            "world_id": self.world_id,
            "revision": self.revision,
            "fixture_id": resolved_id,
            "before_fraction": before,
            "after_fraction": after,
        }

    def _capture_live_state(self) -> Dict[str, Any]:
        obj_qpos = {}
        for oname, obj in self.env.objects.items():
            if getattr(obj, "joints", None):
                obj_qpos[oname] = np.array(self.env.sim.data.get_joint_qpos(obj.joints[0]), dtype=np.float64).copy()
        m = self.env.sim.model
        d = self.env.sim.data
        fx_qpos = {}
        for j in range(m.njnt):
            jname = m.joint_id2name(j) or ""
            if m.jnt_type[j] in (2, 3) and not jname.startswith("robot0_"):
                qadr = m.jnt_qposadr[j]
                fx_qpos[jname] = float(d.qpos[qadr])
        robot_qpos = {}
        for j in range(m.njnt):
            jname = m.joint_id2name(j) or ""
            if jname.startswith("robot0_") or jname.startswith("mobilebase0_"):
                qadr = m.jnt_qposadr[j]
                robot_qpos[jname] = float(d.qpos[qadr])
        return {"obj_qpos": obj_qpos, "fx_qpos": fx_qpos, "robot_qpos": robot_qpos}

    def _migrate_live_state(self, saved: Dict[str, Any], skip_objects: Optional[set] = None) -> None:
        skip = skip_objects or set()
        for oname, q in saved["obj_qpos"].items():
            if oname in skip:
                continue
            obj = self.env.objects.get(oname)
            if obj is not None and getattr(obj, "joints", None):
                self.env.sim.data.set_joint_qpos(obj.joints[0], q)
                self.env.sim.data.set_joint_qvel(obj.joints[0], np.zeros(6, dtype=np.float64))
        m = self.env.sim.model
        d = self.env.sim.data
        for j in range(m.njnt):
            jname = m.joint_id2name(j) or ""
            if jname in saved["fx_qpos"]:
                d.qpos[m.jnt_qposadr[j]] = saved["fx_qpos"][jname]
            elif jname in saved["robot_qpos"]:
                d.qpos[m.jnt_qposadr[j]] = saved["robot_qpos"][jname]
        self.env.sim.forward()

    def insert_object(
        self,
        category: str,
        object_id: Optional[str] = None,
        relation: str = "left_of",
        anchor_id: str = "obj",
        distance_m: float = 0.14,
        dx: float = 0.0,
        dy: float = 0.0,
        dz: float = 0.02,
    ) -> Dict[str, Any]:
        oid = object_id or f"{category}_{len(self.env.objects) + 1:02d}"
        if oid in self.env.objects:
            oid = f"{oid}_{self.revision + 1}"
        saved = self._capture_live_state()
        anchor_pos = self._get_object_pos(anchor_id)
        if anchor_pos is None and anchor_id in self.env.fixtures:
            anchor_pos = list(self.env.fixtures[anchor_id].pos)
        if anchor_pos is None:
            first_obj = next(iter(self.env.objects.keys()), None)
            anchor_pos = self._get_object_pos(first_obj) if first_obj else [0.0, 0.0, 0.95]
        R = _base_R(self.obs)

        ep_meta = copy.deepcopy(self.env.get_ep_meta())
        cfgs = ep_meta.get("object_cfgs") or []
        if not cfgs:
            return {"ok": False, "error": "No base object_cfgs in ep_meta to clone placement"}
        ref_cfg = copy.deepcopy(cfgs[0])
        new_cfg = {
            "name": oid,
            "type": "object",
            "obj_groups": category,
            "placement": copy.deepcopy(ref_cfg.get("placement", {})),
        }
        new_cfg["placement"].pop("try_to_place_in", None)
        ep_meta["object_cfgs"].append(new_cfg)
        self.env.set_ep_meta(ep_meta)
        self.obs = self.env.reset()
        self._migrate_live_state(saved)

        if oid in self.env.objects and getattr(self.env.objects[oid], "joints", None):
            jname = self.env.objects[oid].joints[0]
            qpos = np.array(self.env.sim.data.get_joint_qpos(jname), dtype=np.float64).copy()
            if abs(dx) > 1e-4 or abs(dy) > 1e-4:
                target = np.array([anchor_pos[0] + dx, anchor_pos[1] + dy, anchor_pos[2] + dz], dtype=np.float64)
            else:
                dir_b = {
                    "left_of": np.array([0.0, 1.0, 0.0]),
                    "right_of": np.array([0.0, -1.0, 0.0]),
                    "behind": np.array([1.0, 0.0, 0.0]),
                    "front_of": np.array([-1.0, 0.0, 0.0]),
                    "in_front_of": np.array([-1.0, 0.0, 0.0]),
                }.get(relation, np.array([0.0, 1.0, 0.0]))
                off_w = R @ (dir_b * float(distance_m))
                target = np.array([anchor_pos[0] + off_w[0], anchor_pos[1] + off_w[1], anchor_pos[2] + dz], dtype=np.float64)
            qpos[:3] = target
            self.env.sim.data.set_joint_qpos(jname, qpos)
            self.env.sim.data.set_joint_qvel(jname, np.zeros(6, dtype=np.float64))
            self.env.sim.forward()
        self._settle(10)
        self.revision += 1
        self.edit_history.append({"rev": self.revision, "op": "insert_object", "object_id": oid, "category": category})
        return {
            "ok": True,
            "world_id": self.world_id,
            "revision": self.revision,
            "object_id": oid,
            "category": category,
            "position": self._get_object_pos(oid),
            "objects": list(self.env.objects.keys()),
        }

    def replace_object(self, object_id: str, new_category: str) -> Dict[str, Any]:
        if object_id not in self.env.objects:
            return {"ok": False, "error": f"Object '{object_id}' not found. Available: {list(self.env.objects.keys())}"}
        saved = self._capture_live_state()
        old_pos = self._get_object_pos(object_id)
        ep_meta = copy.deepcopy(self.env.get_ep_meta())
        found = False
        for cfg in ep_meta.get("object_cfgs", []):
            if cfg.get("name") == object_id:
                cfg["obj_groups"] = new_category
                cfg.pop("info", None)
                found = True
                break
        if not found:
            return {"ok": False, "error": f"Object '{object_id}' not in object_cfgs"}
        self.env.set_ep_meta(ep_meta)
        self.obs = self.env.reset()
        self._migrate_live_state(saved, skip_objects={object_id})
        if object_id in self.env.objects and old_pos is not None:
            jname = self.env.objects[object_id].joints[0]
            qpos = np.array(self.env.sim.data.get_joint_qpos(jname), dtype=np.float64).copy()
            qpos[:3] = np.array([old_pos[0], old_pos[1], old_pos[2] + 0.02], dtype=np.float64)
            self.env.sim.data.set_joint_qpos(jname, qpos)
            self.env.sim.data.set_joint_qvel(jname, np.zeros(6, dtype=np.float64))
            self.env.sim.forward()
        self._settle(10)
        self.revision += 1
        self.edit_history.append({"rev": self.revision, "op": "replace_object", "object_id": object_id, "new_category": new_category})
        return {
            "ok": True,
            "world_id": self.world_id,
            "revision": self.revision,
            "object_id": object_id,
            "new_category": new_category,
            "position": self._get_object_pos(object_id),
        }

    def remove_object(self, object_id: str) -> Dict[str, Any]:
        if object_id not in self.env.objects:
            return {"ok": False, "error": f"Object '{object_id}' not found."}
        saved = self._capture_live_state()
        ep_meta = copy.deepcopy(self.env.get_ep_meta())
        ep_meta["object_cfgs"] = [c for c in ep_meta.get("object_cfgs", []) if c.get("name") != object_id]
        self.env.set_ep_meta(ep_meta)
        self.obs = self.env.reset()
        self._migrate_live_state(saved, skip_objects={object_id})
        self._settle(6)
        self.revision += 1
        self.edit_history.append({"rev": self.revision, "op": "remove_object", "object_id": object_id})
        return {"ok": True, "world_id": self.world_id, "revision": self.revision, "removed": object_id, "objects": list(self.env.objects.keys())}

    def change_style(self, style_id: int) -> Dict[str, Any]:
        saved = self._capture_live_state()
        old_style = int(getattr(self.env, "style_id", self.style_id))
        ep_meta = copy.deepcopy(self.env.get_ep_meta())
        ep_meta["style_id"] = int(style_id)
        self.env.set_ep_meta(ep_meta)
        self.obs = self.env.reset()
        self.style_id = int(getattr(self.env, "style_id", style_id))
        self._migrate_live_state(saved)
        self._settle(6)
        rep = repair_objects_to_valid_surfaces(self.env, edge_margin_m=0.06, min_clearance_m=0.055, only_invalid=True)
        if rep.get("repaired_count", 0) > 0:
            self._settle(6)
        self.revision += 1
        self.edit_history.append({"rev": self.revision, "op": "change_style", "from_style": old_style, "to_style": self.style_id})
        return {"ok": True, "world_id": self.world_id, "revision": self.revision, "from_style": old_style, "to_style": self.style_id}

    def insert_custom_mjcf(
        self,
        mjcf_path: str,
        object_id: str = "blender_custom_01",
        relation: str = "left_of",
        anchor_id: str = "obj",
        distance_m: float = 0.16,
    ) -> Dict[str, Any]:
        """Inject a custom MJCF 3D asset (e.g. from Matpool RTX 3090 Blender 5.0.1) directly into the live RoboCasa room!"""
        from robosuite.models.objects import MujocoXMLObject

        mp = Path(mjcf_path)
        if not mp.exists():
            return {"ok": False, "error": f"MJCF file not found: {mjcf_path}"}

        # Capture current anchor & camera state before injecting
        anchor_pos = self._get_object_pos(anchor_id)
        if anchor_pos is None:
            first_obj = next(iter(self.env.objects.keys()), None)
            anchor_pos = self._get_object_pos(first_obj) if first_obj else None
        if anchor_pos is None:
            # Fallback: center of first non-sink counter
            from rule_engine import _get_counter_boxes
            boxes = _get_counter_boxes(self.env)
            if boxes:
                b = boxes[0]
                anchor_pos = [b["cx"], b["cy"], b["top_z"] + 0.05]
            else:
                anchor_pos = [0.5, -0.35, 0.96]

        R = _base_R(self.obs)
        dir_b = {
            "left_of": np.array([0.0, 1.0, 0.0]),
            "right_of": np.array([0.0, -1.0, 0.0]),
            "behind": np.array([1.0, 0.0, 0.0]),
            "front_of": np.array([-1.0, 0.0, 0.0]),
        }.get(relation, np.array([0.0, 1.0, 0.0]))
        off_w = R @ (dir_b * float(distance_m))
        target_xyz = np.array([anchor_pos[0] + off_w[0], anchor_pos[1] + off_w[1], anchor_pos[2] + 0.03], dtype=np.float64)

        saved = self._capture_live_state()
        custom_obj = MujocoXMLObject(fname=str(mp), name=object_id, joints=[dict(type="free", damping="0.0005")])
        self.env.objects[object_id] = custom_obj
        self.env.model.merge_objects([custom_obj])
        xml = self.env.model.get_xml()
        if self.room_overview_cam_tag and 'name="room_overview"' not in xml:
            xml = xml.replace("<worldbody>", "<worldbody>\n    " + self.room_overview_cam_tag, 1)
        self.env.reset_from_xml_string(xml)
        self._migrate_live_state(saved)

        if getattr(custom_obj, "joints", None):
            jname = custom_obj.joints[0]
            q = np.array(self.env.sim.data.get_joint_qpos(jname), dtype=np.float64).copy()
            q[:3] = target_xyz
            self.env.sim.data.set_joint_qpos(jname, q)
            self.env.sim.data.set_joint_qvel(jname, np.zeros(6, dtype=np.float64))
            self.env.sim.forward()

        rep = repair_objects_to_valid_surfaces(self.env, edge_margin_m=0.05, min_clearance_m=0.055, only_invalid=True)
        self._settle(10)
        self.revision += 1
        self.edit_history.append({"rev": self.revision, "op": "insert_custom_mjcf", "object_id": object_id, "mjcf_path": str(mp)})
        return {
            "ok": True,
            "world_id": self.world_id,
            "revision": self.revision,
            "object_id": object_id,
            "mjcf_path": str(mp),
            "position": self._get_object_pos(object_id),
            "tier1_repair": rep,
        }

    def generate_variants(
        self,
        out_dir: str,
        axes: Optional[List[str]] = None,
        target_object: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Generate controllable single-factor counterfactual variants (V1..V5) from the current frozen world!"""
        base_snap = "__variants_base__"
        self.snapshot(base_snap)
        out_p = Path(out_dir)
        out_p.mkdir(parents=True, exist_ok=True)
        axes = axes or ["position_shift", "door_angle", "style_swap", "occlusion"]
        oids = list(self.env.objects.keys())
        tgt = target_object or (oids[0] if oids else None)
        variants_out: List[Dict[str, Any]] = []

        try:
            for idx, axis in enumerate(axes):
                self.restore(base_snap)
                v_id = f"V{idx + 1}_{axis}"
                change_info: Dict[str, Any] = {"axis": axis}
                if axis == "position_shift" and tgt:
                    change_info["edit"] = self.move_object(tgt, dx=-0.07, dy=0.04)
                elif axis == "door_angle":
                    art = [f["id"] for f in self.world_graph()["fixtures"] if f["articulated"]]
                    if art:
                        change_info["edit"] = self.set_fixture_state(art[0], open_fraction=0.70)
                elif axis == "style_swap":
                    new_s = 8 if self.style_id != 8 else 4
                    change_info["edit"] = self.change_style(new_s)
                elif axis == "occlusion" and len(oids) >= 2:
                    occ = oids[-1] if oids[-1] != tgt else oids[0]
                    r_spec = {"perception_task_rules": [{"type": "occlusion", "target": tgt, "occluder": occ, "ratio_range": [0.25, 0.85]}]}
                    change_info["edit"] = self.apply_rules(r_spec, auto_solve=True)
                elif axis == "object_category" and tgt:
                    change_info["edit"] = self.replace_object(tgt, "mug")

                diff = self.diff_world(base_snap)
                ver = self.verify_6layer(required_objects=[tgt] if tgt else [])
                obs_r = self.observe(tag=v_id, include_b64=False)
                v_rec = {
                    "variant_id": v_id,
                    "axis": axis,
                    "diff": {"moved_objects": diff.get("moved_objects", []), "changed_fixtures": diff.get("changed_fixtures", [])},
                    "verified": ver["ok"],
                    "verification": {k: ver[k] for k in ["semantic_valid", "spatial_valid", "physics_valid", "functional_valid", "reachable"]},
                    "panel_path": obs_r.get("panel_path", ""),
                }
                variants_out.append(v_rec)
            (out_p / "variants_manifest.json").write_text(json.dumps(variants_out, ensure_ascii=False, indent=2), encoding="utf-8")
            return {
                "ok": True,
                "world_id": self.world_id,
                "total_variants": len(variants_out),
                "verified_variants": sum(1 for v in variants_out if v["verified"]),
                "manifest_path": str(out_p / "variants_manifest.json"),
                "variants": variants_out,
            }
        finally:
            self.restore(base_snap)
            self.snapshots.pop(base_snap, None)

    def add_furniture(self, furniture_cfg: Dict[str, Any]) -> Dict[str, Any]:
        from robosuite.models.objects import MujocoXMLObject
        import math as _m

        ftype = str(furniture_cfg.get("type", "coffee_table"))
        fname = str(furniture_cfg.get("name") or f"{ftype}_{len(self.custom_furniture_meta) + 1}")
        fx = float(furniture_cfg.get("x", 2.0))
        fy = float(furniture_cfg.get("y", -1.8))
        fyaw = float(furniture_cfg.get("yaw_deg", 0.0))
        meta = compile_furniture_mjcf(
            furniture_type=ftype,
            name=fname,
            x=fx,
            y=fy,
            yaw_deg=fyaw,
            width=furniture_cfg.get("width"),
            depth=furniture_cfg.get("depth"),
            height=furniture_cfg.get("height"),
            wood_style=str(furniture_cfg.get("wood_style", "oak")),
            fabric_rgba=str(furniture_cfg.get("fabric_rgba", "0.28 0.35 0.44 1")),
            accent_rgba=str(furniture_cfg.get("accent_rgba", "0.80 0.50 0.28 1")),
            out_dir=self.work_dir / "furniture_mjcf",
        )
        saved = self._capture_live_state()
        fobj = MujocoXMLObject(fname=meta["mjcf_path"], name=fname, joints=None)
        body = fobj.get_obj()
        body.set("pos", f"{fx:.4f} {fy:.4f} 0.0")
        body.set("euler", f"0 0 {_m.radians(fyaw):.5f}")
        self.env.model.merge_objects([fobj])
        xml = self.env.model.get_xml()
        if self.room_overview_cam_tag and 'name="room_overview"' not in xml:
            xml = xml.replace("<worldbody>", "<worldbody>\n    " + self.room_overview_cam_tag, 1)
        self.env.reset_from_xml_string(xml)
        self._migrate_live_state(saved)
        self._settle(4)
        self.custom_furniture_meta[fname] = meta
        self.revision += 1
        self.edit_history.append({"rev": self.revision, "op": "add_furniture", "name": fname, "type": ftype})
        return {"ok": True, "world_id": self.world_id, "revision": self.revision, "furniture": meta}

    def set_physics(
        self,
        target_id: str,
        mass_kg: Optional[float] = None,
        friction: Optional[float] = None,
        damping: Optional[float] = None,
    ) -> Dict[str, Any]:
        res = set_live_physics(self.env, target_id=target_id, mass_kg=mass_kg, friction=friction, damping=damping)
        if res.get("ok"):
            self._settle(4)
            self.revision += 1
            self.edit_history.append({"rev": self.revision, "op": "set_physics", **res})
        return {"world_id": self.world_id, "revision": self.revision, **res}

    def set_lighting(
        self,
        intensity: Optional[float] = None,
        ambient: Optional[float] = None,
        color_rgb: Optional[List[float]] = None,
        light_pos_offset: Optional[List[float]] = None,
    ) -> Dict[str, Any]:
        res = set_live_lighting(self.env, intensity=intensity, ambient=ambient, color_rgb=color_rgb, light_pos_offset=light_pos_offset)
        if res.get("ok"):
            self._settle(1)
            self.revision += 1
            self.edit_history.append({"rev": self.revision, "op": "set_lighting", **res})
        return {"world_id": self.world_id, "revision": self.revision, **res}

    def define_task(self, goals: List[Dict[str, Any]], language: str = "") -> Dict[str, Any]:
        self.custom_task_spec = {"language": language, "goals": goals}
        ev = evaluate_task_spec(self.env, self.custom_task_spec, custom_furniture=self.custom_furniture_meta)
        self.revision += 1
        self.edit_history.append({"rev": self.revision, "op": "define_task", "language": language, "num_goals": len(goals)})
        return {"ok": True, "world_id": self.world_id, "revision": self.revision, "task_spec": self.custom_task_spec, "initial_eval": ev}

    def check_task(self) -> Dict[str, Any]:
        if self.custom_task_spec:
            ev = evaluate_task_spec(self.env, self.custom_task_spec, custom_furniture=self.custom_furniture_meta)
            return {"world_id": self.world_id, "revision": self.revision, "mode": "custom_task_verifier", **ev}
        ok = bool(self.env._check_success()) if hasattr(self.env, "_check_success") else False
        return {"ok": ok, "world_id": self.world_id, "revision": self.revision, "mode": "robocasa_native"}

    def apply_rules(self, rule_spec: Dict[str, Any], auto_solve: bool = True) -> Dict[str, Any]:
        solve_res = None
        if auto_solve:
            solve_res = solve_rules(self.env, self.obs, rule_spec)
            self._settle(10)
            self.revision += 1
            self.edit_history.append({"rev": self.revision, "op": "apply_rules", "actions": solve_res.get("actions_taken", [])})
        eval_res = evaluate_rules(self.env, self.obs, rule_spec)
        return {
            "ok": eval_res["ok"],
            "world_id": self.world_id,
            "revision": self.revision,
            "solved": solve_res,
            "evaluation": eval_res,
        }

    def repair_world(self, edge_margin_m: float = 0.06, min_clearance_m: float = 0.055) -> Dict[str, Any]:
        rep = repair_objects_to_valid_surfaces(self.env, edge_margin_m=edge_margin_m, min_clearance_m=min_clearance_m, only_invalid=False)
        self._settle(8)
        self.revision += 1
        return {"ok": True, "world_id": self.world_id, "revision": self.revision, **rep}

    def check_penetrations(self, threshold_m: float = -0.008) -> Dict[str, Any]:
        """Audit live MuJoCo contacts for severe interpenetration (clipping)."""
        m, d = self.env.sim.model, self.env.sim.data
        bad = []
        for i in range(int(d.ncon)):
            c = d.contact[i]
            if float(c.dist) < threshold_m:
                g1 = m.geom_id2name(int(c.geom1)) or f"geom_{c.geom1}"
                g2 = m.geom_id2name(int(c.geom2)) or f"geom_{c.geom2}"
                # Ignore internal self-contacts within the same robot/fixture prefix
                p1, p2 = g1.split("_")[0], g2.split("_")[0]
                if p1 == p2:
                    continue
                bad.append({"geom1": g1, "geom2": g2, "penetration_mm": round(-float(c.dist) * 1000.0, 2)})
        return {"ok": len(bad) == 0, "severe_penetrations": len(bad), "details": bad[:12]}

    def render_free_cam(
        self,
        azimuth_deg: float = 45.0,
        elevation_deg: float = -28.0,
        distance_m: float = 3.2,
        lookat: Optional[List[float]] = None,
        fovy: float = 58.0,
        width: int = 512,
        height: int = 384,
        tag: str = "freecam",
        include_b64: bool = True,
    ) -> Dict[str, Any]:
        """Render the live MuJoCo room from ANY 3D spherical orbit angle (zero XML reload, ~15ms)."""
        import math as _m
        m = self.env.sim.model
        cam_name = "free_cam" if "free_cam" in m.camera_names else ("room_overview" if "room_overview" in m.camera_names else None)
        if cam_name is None:
            return {"ok": False, "error": "No free_cam/room_overview camera in active world."}
        cid = m.camera_name2id(cam_name)
        if lookat and len(lookat) == 3:
            tgt = np.array([float(lookat[0]), float(lookat[1]), float(lookat[2])], dtype=np.float64)
        else:
            tgt = np.array([self.room_center[0], self.room_center[1], 0.72], dtype=np.float64)
        az = _m.radians(float(azimuth_deg))
        el = _m.radians(max(-85.0, min(-5.0, float(elevation_deg))))
        dist = max(0.8, min(8.0, float(distance_m)))
        # Eye position in spherical coordinates around lookat
        ex = tgt[0] + dist * _m.cos(el) * _m.cos(az)
        ey = tgt[1] + dist * _m.cos(el) * _m.sin(az)
        ez = max(0.25, tgt[2] - dist * _m.sin(el))
        if float(elevation_deg) > -65.0:
            rw, rd, rh = self.room_dims
            ex = min(max(ex, 0.14), rw - 0.14)
            ey = min(max(ey, -rd + 0.14), -0.14)
            ez = min(max(ez, 0.28), rh - 0.14)
        eye = np.array([ex, ey, ez], dtype=np.float64)

        fwd = tgt - eye
        fwd = fwd / max(1e-6, np.linalg.norm(fwd))
        right = np.cross(fwd, np.array([0.0, 0.0, 1.0]))
        if np.linalg.norm(right) < 1e-4:
            right = np.array([1.0, 0.0, 0.0])
        right = right / np.linalg.norm(right)
        up = np.cross(right, fwd)
        # MuJoCo camera looks along -Z, with +X = right, +Y = up
        R = np.column_stack([right, up, -fwd])
        # Convert 3x3 rotation matrix to quaternion [w, x, y, z]
        tr = R[0, 0] + R[1, 1] + R[2, 2]
        if tr > 0:
            S = _m.sqrt(tr + 1.0) * 2.0
            qw = 0.25 * S
            qx = (R[2, 1] - R[1, 2]) / S
            qy = (R[0, 2] - R[2, 0]) / S
            qz = (R[1, 0] - R[0, 1]) / S
        elif (R[0, 0] > R[1, 1]) and (R[0, 0] > R[2, 2]):
            S = _m.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
            qw = (R[2, 1] - R[1, 2]) / S
            qx = 0.25 * S
            qy = (R[0, 1] + R[1, 0]) / S
            qz = (R[0, 2] + R[2, 0]) / S
        elif R[1, 1] > R[2, 2]:
            S = _m.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
            qw = (R[0, 2] - R[2, 0]) / S
            qx = (R[0, 1] + R[1, 0]) / S
            qy = 0.25 * S
            qz = (R[1, 2] + R[2, 1]) / S
        else:
            S = _m.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
            qw = (R[1, 0] - R[0, 1]) / S
            qx = (R[0, 2] + R[2, 0]) / S
            qy = (R[1, 2] + R[2, 1]) / S
            qz = 0.25 * S

        m.cam_pos[cid] = eye
        m.cam_quat[cid] = np.array([qw, qx, qy, qz], dtype=np.float64)
        m.cam_fovy[cid] = float(fovy)
        self.env.sim.forward()
        img = self.env.sim.render(camera_name=cam_name, width=int(width), height=int(height))
        im = Image.fromarray(np.flipud(img).copy())
        out_p = self.work_dir / f"{tag}_az{int(azimuth_deg)}_el{int(elevation_deg)}.png"
        im.save(out_p)
        res = {
            "ok": True,
            "world_id": self.world_id,
            "camera": cam_name,
            "azimuth_deg": float(azimuth_deg),
            "elevation_deg": float(elevation_deg),
            "distance_m": dist,
            "lookat": [round(float(v), 3) for v in tgt],
            "eye": [round(float(v), 3) for v in eye],
            "image_path": str(out_p),
        }
        if include_b64:
            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=85)
            res["_image_b64"] = base64.b64encode(buf.getvalue()).decode("ascii")
        return res

    def export_xml(self, out_path: Optional[str] = None) -> Dict[str, Any]:
        p = Path(out_path) if out_path else (self.work_dir / f"{self.world_id}_live.xml")
        p.parent.mkdir(parents=True, exist_ok=True)
        xml = self.env.model.get_xml()
        if self.room_overview_cam_tag and 'name="room_overview"' not in xml:
            xml = xml.replace("<worldbody>", "<worldbody>\n    " + self.room_overview_cam_tag, 1)
        p.write_text(xml, encoding="utf-8")
        return {"ok": True, "world_id": self.world_id, "xml_path": str(p)}

    def observe(self, tag: str = "obs", include_b64: bool = True) -> Dict[str, Any]:
        self._settle(1)
        pil_imgs = []
        saved = {}
        try:
            if "room_overview" in self.env.sim.model.camera_names:
                ov = self.env.sim.render(camera_name="room_overview", width=384, height=288)
                ov_im = Image.fromarray(np.flipud(ov).copy())
                ov_p = self.work_dir / f"{tag}_rev{self.revision}_room_overview.png"
                ov_im.save(ov_p)
                saved["room_overview"] = str(ov_p)
                pil_imgs.append(ov_im)
        except Exception:
            pass
        for cam, _ in CAMERAS:
            key = f"{cam}_image"
            if key in self.obs:
                img = np.flipud(self.obs[key]).copy()
                im = Image.fromarray(img)
                p = self.work_dir / f"{tag}_rev{self.revision}_{cam}.png"
                im.save(p)
                saved[cam] = str(p)
                pil_imgs.append(im)
        panel_path = ""
        b64 = ""
        if pil_imgs:
            w = sum(im.width for im in pil_imgs)
            h = max(im.height for im in pil_imgs)
            panel = Image.new("RGB", (w, h))
            x = 0
            for im in pil_imgs:
                panel.paste(im, (x, 0))
                x += im.width
            pp = self.work_dir / f"{tag}_rev{self.revision}_panel.png"
            panel.save(pp)
            panel_path = str(pp)
            if include_b64:
                sm = panel.copy()
                sm.thumbnail((1024, 512))
                buf = io.BytesIO()
                sm.save(buf, format="JPEG", quality=82)
                b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        res = {
            "ok": bool(panel_path),
            "world_id": self.world_id,
            "revision": self.revision,
            "images": saved,
            "panel_path": panel_path,
        }
        if b64:
            res["_image_b64"] = b64
        return res

    def verify_6layer(
        self,
        required_objects: Optional[List[str]] = None,
        required_fixtures: Optional[List[str]] = None,
        run_execution_check: bool = False,
    ) -> Dict[str, Any]:
        graph = self.world_graph()
        obj_ids = [o["id"] for o in graph["objects"]]
        fx_ids = [f["id"] for f in graph["fixtures"]]
        missing_sem = []
        for req in (required_objects or []):
            if not any(req.lower() in oid.lower() for oid in obj_ids):
                missing_sem.append(f"object:{req}")
        for req in (required_fixtures or []):
            if not any(req.lower() in fid.lower() for fid in fx_ids):
                missing_sem.append(f"fixture:{req}")
        g1_semantic = len(missing_sem) == 0 and len(obj_ids) > 0 and len(fx_ids) > 0

        spatial_issues = []
        positions = []
        for o in graph["objects"]:
            p = o["position"]
            if p is None or any(not np.isfinite(v) for v in p):
                spatial_issues.append(f"{o['id']}:non_finite")
            elif p[2] < 0.45:
                spatial_issues.append(f"{o['id']}:fell_to_floor(z={p[2]})")
            else:
                positions.append((o["id"], np.array(p)))
        for i in range(len(positions)):
            for j in range(i + 1, len(positions)):
                d_mm = float(np.linalg.norm(positions[i][1] - positions[j][1])) * 1000.0
                if d_mm < 20.0:
                    spatial_issues.append(f"overlap:{positions[i][0]}-{positions[j][0]}({d_mm:.1f}mm)")
        g2_spatial = len(spatial_issues) == 0

        self._settle(5)
        max_vel = 0.0
        for oname, obj in self.env.objects.items():
            if getattr(obj, "joints", None):
                qv = np.asarray(self.env.sim.data.get_joint_qvel(obj.joints[0]), dtype=np.float64)
                max_vel = max(max_vel, float(np.linalg.norm(qv[:3])))
        qpos_finite = bool(np.all(np.isfinite(self.env.sim.data.qpos)))
        g3_physics = qpos_finite and (max_vel < 0.08)

        art_fxs = [f for f in graph["fixtures"] if f["articulated"]]
        g4_functional = len(art_fxs) > 0

        reach_issues = []
        bp = np.asarray(self.obs["robot0_base_pos"], dtype=np.float64)
        for oid, pos in positions:
            if oid == "obj" or len(positions) == 1:
                xy_dist = float(np.linalg.norm(pos[:2] - bp[:2]))
                if xy_dist > 2.5:
                    reach_issues.append(f"{oid}:too_far({xy_dist:.2f}m)")
                if not (0.55 <= pos[2] <= 1.85):
                    reach_issues.append(f"{oid}:z_out_of_envelope({pos[2]:.2f}m)")
        g5_reachable = len(reach_issues) == 0

        exec_ok = self.last_execution_ok
        if run_execution_check:
            self.snapshot("__g6_pre_exec__")
            try:
                ok_exec, _, _ = self._execute_current_world_episode(record=False)
                exec_ok = bool(ok_exec)
                self.last_execution_ok = exec_ok
            finally:
                self.restore("__g6_pre_exec__")
                self.snapshots.pop("__g6_pre_exec__", None)

        all_env_valid = bool(g1_semantic and g2_spatial and g3_physics and g4_functional and g5_reachable)
        report = {
            "ok": all_env_valid and (exec_ok if run_execution_check else True),
            "world_id": self.world_id,
            "revision": self.revision,
            "semantic_valid": g1_semantic,
            "spatial_valid": g2_spatial,
            "physics_valid": g3_physics,
            "functional_valid": g4_functional,
            "reachable": g5_reachable,
            "execution_success": exec_ok,
            "dataset_accepted": bool(self.last_dataset_dir),
            "diagnostics": {
                "missing_semantic": missing_sem,
                "spatial_issues": spatial_issues,
                "max_object_vel_mps": round(max_vel, 5),
                "articulated_fixtures_count": len(art_fxs),
                "reach_issues": reach_issues,
            },
        }
        self.last_verification = report
        return report

    def _execute_current_world_episode(self, record: bool = True) -> Tuple[bool, Optional[EpisodeRecorder], Dict[str, Any]]:
        if self.custom_task_spec and self.custom_task_spec.get("goals"):
            g0 = self.custom_task_spec["goals"][0]
            oid = str(g0.get("object") or g0.get("object_id") or "")
            cname = str(g0.get("container") or g0.get("target") or g0.get("fixture") or "")
            obj_p = _resolve_obj_pos(self.env, oid)
            _, fx = _resolve_fixture(self.env, cname)
            cfx = None
            if fx is None and self.custom_furniture_meta:
                ql = cname.lower()
                for ck, cv in self.custom_furniture_meta.items():
                    if ql == ck.lower() or ql in ck.lower() or ql in str(cv.get("type", "")).lower():
                        cfx = cv
                        break
            if obj_p is not None and (fx is not None or cfx is not None):
                rec = EpisodeRecorder(self.env)
                obs = self.obs
                if fx is not None:
                    dest_p = np.asarray(fx.pos, dtype=float)
                    drop_dz = 0.12 if str(g0.get("predicate", "inside")).lower() == "inside" else float(fx.size[2]) * 0.5 + 0.08
                else:
                    # Drop on custom furniture top surface (e.g. coffee_table / study_desk / bookshelf)
                    surfs = cfx.get("support_surfaces") or {}
                    s0 = surfs.get("top") or (next(iter(surfs.values())) if surfs else None)
                    if s0 is not None:
                        dest_p = np.asarray(s0["center"], dtype=float)
                        drop_dz = 0.08
                    else:
                        dest_p = np.array([cfx["pos"][0], cfx["pos"][1], float(cfx["size"][2])], dtype=float)
                        drop_dz = 0.08
                obs = _move_base_to_xy(rec, obs, obj_p[:2], grip=-1.0, standoff=0.46)
                obs = _move_eef_to(rec, obs, obj_p + np.array([0.0, 0.0, 0.14]), grip=-1.0)
                obs = _move_eef_to(rec, obs, obj_p + np.array([0.0, 0.0, -0.010]), grip=-1.0)
                obs = _hold_grip(rec, obs, grip=1.0, steps=22)
                lift_z = max(float(obj_p[2]) + 0.24, float(dest_p[2]) + drop_dz + 0.08)
                obs = _move_eef_to(rec, obs, np.array([obj_p[0], obj_p[1], lift_z]), grip=1.0, max_steps=90)
                cur_obj_p = _resolve_obj_pos(self.env, oid)
                lifted_m = float(cur_obj_p[2] - obj_p[2]) if cur_obj_p is not None else 0.0
                obs = _move_base_to_xy(rec, obs, dest_p[:2], grip=1.0, standoff=0.46)
                obs = _move_eef_to(rec, obs, np.array([dest_p[0], dest_p[1], lift_z]), grip=1.0, max_steps=85)
                obs = _move_eef_to(rec, obs, np.array([dest_p[0], dest_p[1], dest_p[2] + drop_dz]), grip=1.0, max_steps=85)
                obs = _hold_grip(rec, obs, grip=-1.0, steps=18)
                obs = _move_eef_to(rec, obs, np.array([dest_p[0], dest_p[1], lift_z]), grip=-1.0, max_steps=35)
                self.obs = obs
                ev = evaluate_task_spec(self.env, self.custom_task_spec, custom_furniture=self.custom_furniture_meta)
                ok = bool(ev["ok"])
                meta = {
                    "world_id": self.world_id,
                    "revision": self.revision,
                    "task": self.task,
                    "lang": self.custom_task_spec.get("language") or f"Place {oid} into {cname}",
                    "layout_id": -99,
                    "style_id": self.style_id,
                    "lifted_m": round(lifted_m, 4),
                    "steps": len(rec.actions),
                    "success": ok,
                    "verifier_eval": ev,
                }
                return ok, (rec if record else None), meta
        ok, rec, meta = run_pick_place_episode(self.env, self.task, obs=self.obs)
        meta["world_id"] = self.world_id
        meta["revision"] = self.revision
        return ok, (rec if record else None), meta

    def collect_from_world(self, out_dir: str, restore_after: bool = True) -> Dict[str, Any]:
        snap_key = "__pre_collect__"
        self.snapshot(snap_key)
        pre_graph = self.world_graph()
        try:
            ok, rec, meta = self._execute_current_world_episode(record=True)
            self.last_execution_ok = bool(ok)
            out_p = Path(out_dir)
            out_p.mkdir(parents=True, exist_ok=True)
            (out_p / "world_spec_v3.json").write_text(json.dumps(pre_graph, ensure_ascii=False, indent=2), encoding="utf-8")
            info = {}
            if ok and rec is not None:
                lerobot_dir = out_p / "lerobot_v21"
                info = export_lerobot_v21(lerobot_dir, [(rec, meta)])
                self.last_dataset_dir = str(lerobot_dir)
            return {
                "ok": ok,
                "world_id": self.world_id,
                "revision": pre_graph["revision"],
                "meta": meta,
                "world_spec_path": str(out_p / "world_spec_v3.json"),
                "lerobot_dir": self.last_dataset_dir if ok else "",
                "lerobot_info": info,
            }
        finally:
            if restore_after:
                self.restore(snap_key)
                self.snapshots.pop(snap_key, None)


class WorldManager:
    def __init__(self):
        self._lock = threading.Lock()
        self._worlds: Dict[str, LiveWorld] = {}

    def handle(self, action: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            if action == "health":
                return {"ok": True, "active_worlds": sorted(self._worlds.keys())}
            if action == "create_world":
                return self._create_world(payload)
            if action == "search_assets":
                return search_catalog(query=str(payload.get("query", "")), room_type=str(payload.get("room_type", "")), source=str(payload.get("source", "")), kind=str(payload.get("kind", "")), limit=int(payload.get("limit", 30)))
            if action == "create_custom_room":
                return self._create_custom_room(payload)
            if action == "close_world":
                wid = payload["world_id"]
                w = self._worlds.pop(wid, None)
                if w is not None:
                    w.env.close()
                return {"ok": True, "closed": wid}

            wid = payload.get("world_id")
            if not wid or wid not in self._worlds:
                return {"ok": False, "error": f"Unknown world_id '{wid}'. Active: {sorted(self._worlds.keys())}"}
            w = self._worlds[wid]

            if action == "get_world_graph":
                return {"ok": True, "world_graph": w.world_graph()}
            if action == "snapshot":
                return w.snapshot(payload["label"])
            if action == "restore":
                return w.restore(payload["label"])
            if action == "diff_world":
                return w.diff_world(payload["label_a"], payload.get("label_b"))
            if action == "move_object":
                return w.move_object(
                    object_id=payload["object_id"],
                    x=payload.get("x"),
                    y=payload.get("y"),
                    z=payload.get("z"),
                    dx=float(payload.get("dx", 0.0)),
                    dy=float(payload.get("dy", 0.0)),
                    dz=float(payload.get("dz", 0.0)),
                    relation=payload.get("relation"),
                    anchor_id=payload.get("anchor_id"),
                    distance_m=float(payload.get("distance_m", 0.12)),
                    settle_steps=int(payload.get("settle_steps", 10)),
                )
            if action == "set_fixture_state":
                return w.set_fixture_state(
                    fixture_id=payload["fixture_id"],
                    open_fraction=float(payload.get("open_fraction", 0.75)),
                    settle_steps=int(payload.get("settle_steps", 8)),
                )
            if action == "insert_object":
                return w.insert_object(
                    category=str(payload["category"]),
                    object_id=payload.get("object_id"),
                    relation=str(payload.get("relation", "left_of")),
                    anchor_id=str(payload.get("anchor_id", "obj")),
                    distance_m=float(payload.get("distance_m", 0.14)),
                    dx=float(payload.get("dx", 0.0)),
                    dy=float(payload.get("dy", 0.0)),
                    dz=float(payload.get("dz", 0.02)),
                )
            if action == "replace_object":
                return w.replace_object(object_id=str(payload["object_id"]), new_category=str(payload["new_category"]))
            if action == "remove_object":
                return w.remove_object(object_id=str(payload["object_id"]))
            if action == "change_style":
                return w.change_style(style_id=int(payload["style_id"]))
            if action == "insert_custom_mjcf":
                return w.insert_custom_mjcf(
                    mjcf_path=str(payload["mjcf_path"]),
                    object_id=str(payload.get("object_id", "blender_custom_01")),
                    relation=str(payload.get("relation", "left_of")),
                    anchor_id=str(payload.get("anchor_id", "obj")),
                    distance_m=float(payload.get("distance_m", 0.16)),
                )
            if action == "generate_variants":
                return w.generate_variants(
                    out_dir=str(payload["out_dir"]),
                    axes=payload.get("axes"),
                    target_object=payload.get("target_object"),
                )
            if action == "render_free_cam":
                return w.render_free_cam(azimuth_deg=float(payload.get("azimuth_deg", 45.0)), elevation_deg=float(payload.get("elevation_deg", -28.0)), distance_m=float(payload.get("distance_m", 3.2)), lookat=payload.get("lookat"), fovy=float(payload.get("fovy", 58.0)), width=int(payload.get("width", 512)), height=int(payload.get("height", 384)), tag=str(payload.get("tag", "freecam")), include_b64=bool(payload.get("include_b64", True)))
            if action == "check_penetrations":
                return w.check_penetrations(threshold_m=float(payload.get("threshold_m", -0.008)))
            if action == "export_xml":
                return w.export_xml(out_path=payload.get("out_path"))
            if action == "add_furniture":
                return w.add_furniture(payload.get("furniture") or payload)
            if action == "set_physics":
                return w.set_physics(
                    target_id=str(payload["target_id"]),
                    mass_kg=payload.get("mass_kg"),
                    friction=payload.get("friction"),
                    damping=payload.get("damping"),
                )
            if action == "set_lighting":
                return w.set_lighting(
                    intensity=payload.get("intensity"),
                    ambient=payload.get("ambient"),
                    color_rgb=payload.get("color_rgb"),
                    light_pos_offset=payload.get("light_pos_offset"),
                )
            if action == "define_task":
                return w.define_task(goals=payload.get("goals") or [], language=str(payload.get("language", "")))
            if action == "check_task":
                return w.check_task()
            if action == "apply_rules":
                return w.apply_rules(rule_spec=payload.get("rule_spec") or {}, auto_solve=bool(payload.get("auto_solve", True)))
            if action == "repair_world":
                return w.repair_world(edge_margin_m=float(payload.get("edge_margin_m", 0.06)), min_clearance_m=float(payload.get("min_clearance_m", 0.055)))
            if action == "observe":
                return w.observe(tag=str(payload.get("tag", "obs")), include_b64=bool(payload.get("include_b64", True)))
            if action == "verify_6layer":
                return w.verify_6layer(
                    required_objects=payload.get("required_objects"),
                    required_fixtures=payload.get("required_fixtures"),
                    run_execution_check=bool(payload.get("run_execution_check", False)),
                )
            if action == "collect_from_world":
                return w.collect_from_world(
                    out_dir=payload["out_dir"],
                    restore_after=bool(payload.get("restore_after", True)),
                )
            return {"ok": False, "error": f"Unknown action: {action}"}

    def _create_custom_room(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        import math as _m
        import robosuite
        import robocasa  # noqa: F401
        from robosuite.controllers import load_composite_controller_config
        from robosuite.models.objects import MujocoXMLObject

        wid = str(payload.get("world_id") or f"custom_room_{int(time.time())}")
        if wid in self._worlds:
            self._worlds.pop(wid).env.close()

        room_type = str(payload.get("room_type") or "kitchen").strip().lower()
        default_w = 5.2 if room_type == "open_living_kitchen" else (4.6 if room_type in ("living_room", "study", "bedroom") else 4.2)
        default_d = 4.6 if room_type == "open_living_kitchen" else (4.0 if room_type in ("living_room", "study", "bedroom") else 3.6)
        width_m = float(payload.get("width_m") or default_w)
        depth_m = float(payload.get("depth_m") or default_d)
        height_m = float(payload.get("height_m") or 3.0)
        style_id = int(payload.get("style_id", 3))
        seed = int(payload.get("seed", 42))
        robot = str(payload.get("robot", "PandaOmron"))
        regs = tuple(r.strip() for r in str(payload.get("obj_registries", "objaverse,lightwheel")).split(",") if r.strip())
        w_px = int(payload.get("width", 384))
        h_px = int(payload.get("height", 288))
        work_dir = Path(payload.get("work_dir") or f"/tmp/robocasa_worlds/{wid}")
        work_dir.mkdir(parents=True, exist_ok=True)

        preset = get_room_preset(room_type, width_m=width_m, depth_m=depth_m) if room_type != "kitchen" else {"zones": {}, "furniture": [], "robot_spawn": None}
        zones = payload.get("zones")
        if zones is None:
            zones = preset.get("zones") or {}
        if not zones and room_type == "kitchen":
            zones = {
                "north": {
                    "bottom_items": [{"type": "counter", "width": 0.9}, {"type": "sink", "width": 0.95}, {"type": "stove", "width": 0.76}, {"type": "counter", "width": 0.9}],
                    "top_items": [{"type": "hinge_cabinet", "width": 0.9}, {"type": "hinge_cabinet", "width": 0.95}, {"type": "microwave", "width": 0.76}, {"type": "hinge_cabinet", "width": 0.9}],
                }
            }
        furniture_list = payload.get("furniture")
        if furniture_list is None:
            furniture_list = preset.get("furniture") or []

        spec = CompositionalRoomSpec(width_m=width_m, depth_m=depth_m, height_m=height_m, style_id=style_id)
        for wall_name, zcfg in (zones or {}).items():
            spec.add_wall_zone(
                wall=wall_name,
                bottom_items=zcfg.get("bottom_items") or zcfg.get("bottom") or [],
                top_items=zcfg.get("top_items") or zcfg.get("top") or [],
                appliances=zcfg.get("appliances") or [],
                start_offset_m=float(zcfg.get("start_offset_m", 0.0)),
            )
        for st in (payload.get("stools") or []):
            spec.add_stool(float(st.get("x", 1.8)), float(st.get("y", -2.6)), float(st.get("yaw_deg", 0.0)))

        if furniture_list:
            furniture_list = resolve_furniture_overlaps(furniture_list, width_m=width_m, depth_m=depth_m)
        from robocasa.utils import env_utils as _rc_eu
        if not zones:
            rx, ry, ryaw = find_collision_free_robot_spawn(furniture_list, width_m=width_m, depth_m=depth_m)
            _rc_eu._EUA_CUSTOM_ROBOT_SPAWN = (rx, ry, ryaw)
        else:
            _rc_eu._EUA_CUSTOM_ROBOT_SPAWN = None

        layout_dict = spec.compile_layout_dict()
        ctrl = load_composite_controller_config(robot=robot)
        env = robosuite.make(
            env_name="Kitchen",
            robots=robot,
            controller_configs=ctrl,
            layout_ids=layout_dict,
            style_ids=style_id,
            has_renderer=False,
            has_offscreen_renderer=True,
            use_camera_obs=True,
            camera_names=[c for c, _ in CAMERAS],
            camera_widths=w_px,
            camera_heights=h_px,
            obj_registries=regs,
            seed=seed,
            ignore_done=True,
            translucent_robot=False,
        )
        obs = env.reset()
        lw = LiveWorld(
            world_id=wid,
            task=f"CustomFromScratch:{room_type}",
            robot=robot,
            env=env,
            obs=obs,
            layout_id=-99,
            style_id=style_id,
            seed=seed,
            obj_registries=regs,
            work_dir=work_dir,
        )
        lw.room_type = room_type
        lw._settle(3)

        # Split objects into RoboCasa native counter objects vs GSO/furniture-surface objects
        init_objs = payload.get("objects") or []
        rc_counter_objs = []
        gso_or_surface_objs = []
        counters = [k for k in env.fixtures if "counter" in k.lower() and "sink" not in k.lower()]
        for idx, oc in enumerate(init_objs):
            if isinstance(oc, str):
                cat, oname, surf = oc, f"{oc.split(':')[-1]}_{idx + 1:02d}", None
            else:
                cat = str(oc.get("category") or oc.get("id") or "apple")
                oname = str(oc.get("name") or f"{cat.split(':')[-1]}_{idx + 1:02d}")
                surf = oc.get("surface")
            gso_hit = resolve_gso_mjcf(cat.replace("gso:", "")) if (cat.startswith("gso:") or surf or not counters) else None
            if gso_hit is not None:
                gso_or_surface_objs.append({"name": oname, "mjcf_path": gso_hit["mjcf_path"], "surface": surf, "category": cat})
            elif counters and not surf:
                rc_counter_objs.append({"name": oname, "category": cat})
            else:
                # Fallback: try GSO lookup by category, else apple/mug
                gso_fb = resolve_gso_mjcf(cat) or resolve_gso_mjcf("mug")
                if gso_fb is not None:
                    gso_or_surface_objs.append({"name": oname, "mjcf_path": gso_fb["mjcf_path"], "surface": surf, "category": cat})

        # Place RoboCasa native objects on kitchen counters if any
        if rc_counter_objs and counters:
            ep_meta = copy.deepcopy(env.get_ep_meta())
            ep_meta.setdefault("object_cfgs", [])
            ref_counter = counters[0]
            for oc in rc_counter_objs:
                ep_meta["object_cfgs"].append({
                    "name": oc["name"],
                    "type": "object",
                    "obj_groups": oc["category"],
                    "placement": {"fixture": ref_counter, "size": (0.55, 0.35), "pos": (0.0, 0.0)},
                })
            env.set_ep_meta(ep_meta)
            lw.obs = env.reset()
            lw._settle(4)

        # Compile & batch-merge all non-kitchen architectural furniture + GSO 3D-scanned objects + room_overview camera!
        merge_list = []
        furniture_meta: Dict[str, Dict[str, Any]] = {}
        for fidx, fcfg in enumerate(furniture_list):
            ftype = str(fcfg.get("type", "coffee_table"))
            fname = str(fcfg.get("name") or f"{ftype}_{fidx + 1}")
            fx = float(fcfg.get("x", width_m * 0.5))
            fy = float(fcfg.get("y", -depth_m * 0.5))
            fyaw = float(fcfg.get("yaw_deg", 0.0))
            meta = compile_furniture_mjcf(
                furniture_type=ftype,
                name=fname,
                x=fx,
                y=fy,
                yaw_deg=fyaw,
                width=fcfg.get("width"),
                depth=fcfg.get("depth"),
                height=fcfg.get("height"),
                wood_style=str(fcfg.get("wood_style", "oak")),
                fabric_rgba=str(fcfg.get("fabric_rgba", "0.28 0.35 0.44 1")),
                accent_rgba=str(fcfg.get("accent_rgba", "0.80 0.50 0.28 1")),
                out_dir=work_dir / "furniture_mjcf",
            )
            fobj = MujocoXMLObject(fname=meta["mjcf_path"], name=fname, joints=None)
            body = fobj.get_obj()
            body.set("pos", f"{fx:.4f} {fy:.4f} 0.0")
            body.set("euler", f"0 0 {_m.radians(fyaw):.5f}")
            merge_list.append(fobj)
            furniture_meta[fname] = meta

        # Build list of available furniture surfaces for GSO object placement
        def _resolve_surface(surf_spec: Optional[str], idx: int) -> Tuple[float, float, float]:
            if surf_spec:
                parts = surf_spec.split(".")
                fk = parts[0]
                sk = parts[1] if len(parts) > 1 else None
                for k, m in furniture_meta.items():
                    if fk.lower() in k.lower() or fk.lower() in m["type"].lower():
                        surfs = m.get("support_surfaces") or {}
                        s = surfs.get(sk) if sk else (surfs.get("top") or (next(iter(surfs.values())) if surfs else None))
                        if s:
                            cx, cy, cz = s["center"]
                            sw, sd = s["size"]
                            step = ((idx % 3) - 1)
                            if sw >= sd:
                                return cx + step * min(0.18, sw * 0.28), cy, cz + 0.018
                            return cx, cy + step * min(0.18, sd * 0.28), cz + 0.018
            # Default: primary table/desk surface
            for pref in ("coffee_table", "study_desk", "dining_table", "nightstand", "tv_console", "bookshelf"):
                for k, m in furniture_meta.items():
                    if pref in m["type"]:
                        surfs = m.get("support_surfaces") or {}
                        s = surfs.get("top") or (next(iter(surfs.values())) if surfs else None)
                        if s:
                            cx, cy, cz = s["center"]
                            dx = ((idx % 3) - 1) * 0.20
                            return cx + dx, cy, cz + 0.015
            return width_m * 0.5, -depth_m * 0.5, 0.50

        saved_state = lw._capture_live_state()
        placed_gso: List[Tuple[str, Tuple[float, float, float]]] = []
        for gidx, gcfg in enumerate(gso_or_surface_objs):
            gname = gcfg["name"]
            gobj = MujocoXMLObject(fname=gcfg["mjcf_path"], name=gname, joints=[dict(type="free", damping="0.0005")])
            env.objects[gname] = gobj
            merge_list.append(gobj)
            placed_gso.append((gname, _resolve_surface(gcfg.get("surface"), gidx)))
        if merge_list:
            env.model.merge_objects(merge_list)
        xml = env.model.get_xml()
        # Inject wide-angle corner room_overview camera looking toward room center!
        cam_x, cam_y, cam_z = round(width_m * 0.88, 3), round(-depth_m * 0.88, 3), round(min(2.55, height_m - 0.35), 3)
        # Compute xyaxes pointing from (cam_x, cam_y, cam_z) toward (width_m*0.45, -depth_m*0.42, 0.72)
        tgt = np.array([width_m * 0.45, -depth_m * 0.42, 0.72], dtype=np.float64)
        eye = np.array([cam_x, cam_y, cam_z], dtype=np.float64)
        fwd = tgt - eye
        fwd = fwd / max(1e-6, np.linalg.norm(fwd))
        right = np.cross(fwd, np.array([0.0, 0.0, 1.0]))
        right = right / max(1e-6, np.linalg.norm(right))
        up = np.cross(right, fwd)
        xyaxes = f"{right[0]:.4f} {right[1]:.4f} {right[2]:.4f} {up[0]:.4f} {up[1]:.4f} {up[2]:.4f}"
        cam_tag = (
            f'<camera name="room_overview" pos="{cam_x} {cam_y} {cam_z}" xyaxes="{xyaxes}" fovy="58"/>\n    '
            f'<camera name="free_cam" pos="{cam_x} {cam_y} {cam_z}" xyaxes="{xyaxes}" fovy="58"/>'
        )
        lw.room_center = [round(width_m * 0.5, 3), round(-depth_m * 0.45, 3)]
        lw.room_dims = [width_m, depth_m, height_m]
        lw.room_overview_cam_tag = cam_tag
        if 'name="room_overview"' not in xml:
            xml = xml.replace("<worldbody>", "<worldbody>\n    " + cam_tag, 1)
        env.reset_from_xml_string(xml)
        lw._migrate_live_state(saved_state)

        # Position GSO objects cleanly onto their furniture support surfaces
        for gname, (gx, gy, gz) in placed_gso:
            gobj = env.objects[gname]
            jname = gobj.joints[0]
            q = np.array([gx, gy, gz, 1.0, 0.0, 0.0, 0.0], dtype=np.float64)
            env.sim.data.set_joint_qpos(jname, q)
            env.sim.data.set_joint_qvel(jname, np.zeros(6, dtype=np.float64))

        # Position robot base cleanly for non-kitchen rooms if preset provides spawn
        rspawn = payload.get("robot_spawn") or preset.get("robot_spawn")
        if rspawn and len(rspawn) == 3:
            try:
                base_j = env.robots[0].robot_model.joints[0]
                # PandaOmron mobile base has 3 planar joints (x, y, yaw)
                m = env.sim.model
                for j in range(m.njnt):
                    jn = m.joint_id2name(j) or ""
                    if "mobilebase0_joint_mobile_side" in jn:
                        env.sim.data.qpos[m.jnt_qposadr[j]] = float(rspawn[0])
                    elif "mobilebase0_joint_mobile_forward" in jn:
                        env.sim.data.qpos[m.jnt_qposadr[j]] = float(rspawn[1])
                    elif "mobilebase0_joint_mobile_yaw" in jn:
                        env.sim.data.qpos[m.jnt_qposadr[j]] = float(rspawn[2])
            except Exception:
                pass
        env.sim.forward()
        lw.custom_furniture_meta = furniture_meta
        lw._settle(12)

        lw.snapshot("init")
        self._worlds[wid] = lw
        obs_res = lw.observe(tag="init", include_b64=bool(payload.get("include_b64", True)))
        g = lw.world_graph()
        g["from_scratch"] = True
        g["room_type"] = room_type
        g["room_dimensions_m"] = [width_m, depth_m, height_m]
        g["zones_declared"] = sorted(list((zones or {}).keys()))
        g["custom_furniture_count"] = len(furniture_meta)
        pen_audit = lw.check_penetrations()
        return {
            "ok": True,
            "world_id": wid,
            "from_scratch": True,
            "room_type": room_type,
            "penetration_audit": pen_audit,
            "world_graph": g,
            "panel_path": obs_res.get("panel_path", ""),
            "_image_b64": obs_res.get("_image_b64", ""),
        }

    def _create_world(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        import robosuite
        import robocasa  # noqa: F401
        from robosuite.controllers import load_composite_controller_config

        wid = str(payload.get("world_id") or f"world_{int(time.time())}")
        if wid in self._worlds:
            self._worlds.pop(wid).env.close()

        task = str(payload.get("task", "PickPlaceCounterToSink"))
        robot = str(payload.get("robot", "PandaOmron"))
        lid = int(payload.get("layout_id", -1))
        sid = int(payload.get("style_id", -1))
        seed = int(payload.get("seed", 42))
        regs_raw = payload.get("obj_registries", "objaverse,lightwheel")
        regs = tuple(r.strip() for r in str(regs_raw).split(",") if r.strip())
        w_px = int(payload.get("width", 256))
        h_px = int(payload.get("height", 256))
        work_dir = Path(payload.get("work_dir") or f"/tmp/robocasa_worlds/{wid}")

        ctrl = load_composite_controller_config(robot=robot)
        kwargs: Dict[str, Any] = dict(
            env_name=task,
            robots=robot,
            controller_configs=ctrl,
            has_renderer=False,
            has_offscreen_renderer=True,
            use_camera_obs=True,
            camera_names=[c for c, _ in CAMERAS],
            camera_widths=w_px,
            camera_heights=h_px,
            obj_registries=regs,
            seed=seed,
            ignore_done=True,
            translucent_robot=False,
        )
        if lid >= 0:
            kwargs["layout_ids"] = lid
        if sid >= 0:
            kwargs["style_ids"] = sid

        env = robosuite.make(**kwargs)
        obs = env.reset()
        lw = LiveWorld(
            world_id=wid,
            task=task,
            robot=robot,
            env=env,
            obs=obs,
            layout_id=int(getattr(env, "layout_id", lid)),
            style_id=int(getattr(env, "style_id", sid)),
            seed=seed,
            obj_registries=regs,
            work_dir=work_dir,
        )
        lw._settle(5)
        lw.snapshot("init")
        self._worlds[wid] = lw
        obs_res = lw.observe(tag="init", include_b64=bool(payload.get("include_b64", True)))
        return {
            "ok": True,
            "world_id": wid,
            "world_graph": lw.world_graph(),
            "panel_path": obs_res.get("panel_path", ""),
            "_image_b64": obs_res.get("_image_b64", ""),
        }


def make_handler(mgr: WorldManager):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _send(self, code: int, obj: Dict[str, Any]):
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            if self.path == "/health":
                self._send(200, mgr.handle("health", {}))
            else:
                self._send(404, {"ok": False, "error": "not found"})

        def do_POST(self):
            action = self.path.lstrip("/")
            clen = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(clen) if clen > 0 else b"{}"
            try:
                payload = json.loads(body.decode("utf-8"))
                res = mgr.handle(action, payload)
                self._send(200, res)
            except Exception as exc:
                self._send(500, {"ok": False, "error": str(exc), "traceback": traceback.format_exc()[-1500:]})

    return Handler


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8125)
    args = ap.parse_args()
    mgr = WorldManager()
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(mgr))
    print(f"ROBOCASA_WORLD_SERVER_LISTENING http://{args.host}:{args.port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
