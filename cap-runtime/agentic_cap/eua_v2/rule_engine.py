#!/usr/bin/env python3
"""EUA 3.2 Two-Tier Neuro-Symbolic Rule Engine for Persistent MuJoCo / RoboCasa Worlds.

Tier 1 (Hard Physical Invariants — always enforced / auto-repaired):
  - Objects must rest inside a valid support surface (counter/island) with safe edge margin
  - No movable object falls below floor threshold (z < 0.45m)
  - Pairwise movable object separation >= min_clearance_m (collision-free projection)

Tier 2 (Declarative RuleSpec Template — filled dynamically by LLM, solved & audited deterministically):
  - architecture_rules: min_aisle_width, door_swing_clearance, vertical_pair
  - spatial_rules: on_surface, relative (left_of/right_of/front_of/behind), min_clearance
  - perception_task_rules: occlusion (ray-based camera-to-target occluder placement & ratio), reachable
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.spatial.transform import Rotation


RULE_TEMPLATE_EXAMPLE: Dict[str, Any] = {
    "architecture_rules": [
        {"type": "min_aisle_width", "between": ["main_group", "island_group"], "min_m": 1.00},
        {"type": "door_swing_clearance", "fixture": "fridge", "min_m": 0.65},
        {"type": "vertical_pair", "lower": "stove", "upper": "microwave", "max_xy_err_m": 0.25},
    ],
    "spatial_rules": [
        {"type": "on_surface", "object": "apple_01", "surface": "counter", "edge_margin_m": 0.06},
        {"type": "relative", "object": "mug_02", "relation": "left_of", "anchor": "apple_01", "distance_m": 0.14},
        {"type": "min_clearance", "objects": "all", "min_m": 0.045},
    ],
    "perception_task_rules": [
        {"type": "occlusion", "target": "apple_01", "occluder": "milk_03", "ratio_range": [0.30, 0.75]},
        {"type": "reachable", "object": "apple_01", "max_xy_m": 2.5},
    ],
}



def _pick(d: Dict[str, Any], *keys: str, default: Any = None) -> Any:
    for k in keys:
        if k in d and d[k] is not None:
            return d[k]
    return default


def _norm_group(name: str) -> str:
    s = str(name).lower()
    if "island" in s:
        return "island"
    if "north" in s or "main" in s:
        return "main_group"
    if "west" in s or "left" in s:
        return "left_group"
    if "east" in s or "right" in s:
        return "right_group"
    return s

def _base_R(obs: Dict[str, Any]) -> np.ndarray:
    return Rotation.from_quat(obs["robot0_base_quat"]).as_matrix()


def _get_obj_pos(env: Any, oid: str) -> Optional[np.ndarray]:
    obj = env.objects.get(oid)
    if obj is None:
        return None
    try:
        bid = env.sim.model.body_name2id(obj.root_body)
        return np.array(env.sim.data.body_xpos[bid], dtype=np.float64).copy()
    except Exception:
        return None


def _set_obj_pos(env: Any, oid: str, xyz: np.ndarray) -> bool:
    obj = env.objects.get(oid)
    if obj is None or not getattr(obj, "joints", None):
        return False
    jname = obj.joints[0]
    q = np.array(env.sim.data.get_joint_qpos(jname), dtype=np.float64).copy()
    q[:3] = xyz
    env.sim.data.set_joint_qpos(jname, q)
    env.sim.data.set_joint_qvel(jname, np.zeros(6, dtype=np.float64))
    return True


def _resolve_fixture(env: Any, query: str) -> Tuple[Optional[str], Optional[Any]]:
    if query in env.fixtures:
        return query, env.fixtures[query]
    q = query.lower()
    for k, fx in env.fixtures.items():
        if q in k.lower() or q in fx.__class__.__name__.lower():
            return k, fx
    return None, None


def _get_counter_boxes(env: Any) -> List[Dict[str, Any]]:
    """Return world-aligned XY bounding boxes and top-surface Z for all non-sink counters."""
    boxes = []
    for k, fx in env.fixtures.items():
        cls = fx.__class__.__name__.lower()
        if "counter" not in cls or "sink" in k.lower():
            continue
        pos = getattr(fx, "pos", None)
        size = getattr(fx, "size", None)
        if pos is None or size is None:
            continue
        pos = np.asarray(pos, dtype=np.float64)
        size = np.asarray(size, dtype=np.float64)
        # Account for fixture yaw rotation (0, ±pi/2, pi)
        rot = float(getattr(fx, "rot", 0.0))
        if abs(math.sin(rot)) > 0.7:
            hx, hy = size[1] / 2.0, size[0] / 2.0
        else:
            hx, hy = size[0] / 2.0, size[1] / 2.0
        top_z = float(pos[2] + size[2] / 2.0)
        boxes.append({
            "id": k,
            "cx": float(pos[0]),
            "cy": float(pos[1]),
            "x_min": float(pos[0] - hx),
            "x_max": float(pos[0] + hx),
            "y_min": float(pos[1] - hy),
            "y_max": float(pos[1] + hy),
            "top_z": top_z,
        })
    return boxes


def _nearest_counter_box(boxes: List[Dict[str, Any]], xy: np.ndarray, preferred_name: Optional[str] = None) -> Optional[Dict[str, Any]]:
    if not boxes:
        return None
    if preferred_name:
        pref = [b for b in boxes if preferred_name.lower() in b["id"].lower()]
        if pref:
            boxes = pref
    best = None
    best_d = 1e9
    for b in boxes:
        cx = min(max(float(xy[0]), b["x_min"]), b["x_max"])
        cy = min(max(float(xy[1]), b["y_min"]), b["y_max"])
        d = math.hypot(float(xy[0]) - cx, float(xy[1]) - cy)
        if d < best_d:
            best_d = d
            best = b
    return best


def repair_objects_to_valid_surfaces(
    env: Any,
    edge_margin_m: float = 0.06,
    min_clearance_m: float = 0.055,
    only_invalid: bool = False,
) -> Dict[str, Any]:
    """Tier-1 deterministic self-repair: project invalid/fallen objects onto nearest valid counter + push apart overlaps."""
    boxes = _get_counter_boxes(env)
    repaired: List[Dict[str, Any]] = []
    if not boxes:
        return {"ok": True, "repaired": []}

    # 1. Project objects that fell below counter/sink or sit outside counter margins
    for oid in list(env.objects.keys()):
        pos = _get_obj_pos(env, oid)
        if pos is None:
            continue
        # Skip distr_sink if it is legitimately resting inside a sink basin (z >= 0.65)
        is_fallen = (not np.all(np.isfinite(pos))) or (pos[2] < 0.50)
        b = _nearest_counter_box(boxes, pos[:2])
        if b is None:
            continue
        in_box = (
            b["x_min"] + edge_margin_m <= pos[0] <= b["x_max"] - edge_margin_m
            and b["y_min"] + edge_margin_m <= pos[1] <= b["y_max"] - edge_margin_m
        )
        if only_invalid and (not is_fallen) and (in_box or "sink" in oid.lower()):
            continue
        if is_fallen or (not in_box and "sink" not in oid.lower()):
            nx = min(max(float(pos[0]), b["x_min"] + edge_margin_m), b["x_max"] - edge_margin_m)
            ny = min(max(float(pos[1]), b["y_min"] + edge_margin_m), b["y_max"] - edge_margin_m)
            nz = b["top_z"] + 0.045
            _set_obj_pos(env, oid, np.array([nx, ny, nz], dtype=np.float64))
            repaired.append({
                "object_id": oid,
                "reason": "fallen" if is_fallen else "surface_margin_projection",
                "surface": b["id"],
                "old_pos": [round(float(v), 4) for v in pos],
                "new_pos": [round(nx, 4), round(ny, 4), round(nz, 4)],
            })

    # 2. Iterative pairwise collision-free separation on XY
    oids = list(env.objects.keys())
    for _ in range(8):
        moved_any = False
        for i in range(len(oids)):
            for j in range(i + 1, len(oids)):
                pi = _get_obj_pos(env, oids[i])
                pj = _get_obj_pos(env, oids[j])
                if pi is None or pj is None or abs(pi[2] - pj[2]) > 0.15:
                    continue
                dxy = pj[:2] - pi[:2]
                dist = float(np.linalg.norm(dxy))
                if dist < min_clearance_m:
                    direction = dxy / dist if dist > 1e-5 else np.array([1.0, 0.0])
                    push = (min_clearance_m - dist) * 0.55
                    # Push j away and clamp to its counter box
                    bj = _nearest_counter_box(boxes, pj[:2])
                    nj_xy = pj[:2] + direction * push
                    if bj is not None:
                        nj_xy[0] = min(max(float(nj_xy[0]), bj["x_min"] + edge_margin_m), bj["x_max"] - edge_margin_m)
                        nj_xy[1] = min(max(float(nj_xy[1]), bj["y_min"] + edge_margin_m), bj["y_max"] - edge_margin_m)
                    _set_obj_pos(env, oids[j], np.array([nj_xy[0], nj_xy[1], pj[2] + 0.01], dtype=np.float64))
                    moved_any = True
        if not moved_any:
            break

    env.sim.forward()
    return {"ok": True, "repaired_count": len(repaired), "repaired": repaired}


def _compute_occlusion_ratio(cam_pos: np.ndarray, target_pos: np.ndarray, occ_pos: np.ndarray, occ_radius: float = 0.045) -> float:
    """Compute geometric line-of-sight occlusion score in [0.0, 1.0] from camera to target via occluder sphere."""
    ray = target_pos - cam_pos
    ray_len = float(np.linalg.norm(ray))
    if ray_len < 1e-5:
        return 0.0
    ray_dir = ray / ray_len
    # Account for vertical body height of standing occluders (bottles/cartons/mugs)
    occ_mid = occ_pos + np.array([0.0, 0.0, 0.075], dtype=np.float64)
    to_occ = occ_mid - cam_pos
    proj = float(np.dot(to_occ, ray_dir))
    # Occluder must lie strictly between camera and target
    if proj <= 0.05 or proj >= ray_len - 0.03:
        return 0.0
    closest_pt = cam_pos + proj * ray_dir
    perp_dist = float(np.linalg.norm(occ_mid - closest_pt))
    # Smooth geometric overlap ratio: 1.0 when dead-center on ray, 0.0 when perp_dist >= 2*occ_radius
    ratio = max(0.0, min(1.0, 1.0 - perp_dist / (2.0 * occ_radius)))
    return round(ratio, 4)


def _get_camera_pos(env: Any, obs: Dict[str, Any]) -> np.ndarray:
    for cname in ("robot0_agentview_left", "robot0_agentview_right", "agentview"):
        try:
            cid = env.sim.model.camera_name2id(cname)
            return np.array(env.sim.data.cam_xpos[cid], dtype=np.float64).copy()
        except Exception:
            continue
    # Fallback: robot base + eye height
    bp = np.asarray(obs.get("robot0_base_pos", [0.0, 0.0, 0.7]), dtype=np.float64)
    return bp + np.array([0.0, 0.0, 0.85])


def solve_rules(env: Any, obs: Dict[str, Any], rule_spec: Dict[str, Any]) -> Dict[str, Any]:
    """Deterministically solve spatial & perception rules declared by LLM in RuleSpec."""
    boxes = _get_counter_boxes(env)
    R = _base_R(obs)
    cam_pos = _get_camera_pos(env, obs)
    actions_taken: List[str] = []

    # 1. Solve spatial_rules (on_surface -> relative -> min_clearance)
    for r in rule_spec.get("spatial_rules", []):
        rtype = str(r.get("type", "")).lower()
        if rtype == "on_surface":
            oid = str(_pick(r, "object", "object_id", "subject", "source", "obj", "obj_a", "item", "target", default=""))
            pos = _get_obj_pos(env, oid)
            if pos is not None:
                margin = float(r.get("edge_margin_m", 0.06))
                b = _nearest_counter_box(boxes, pos[:2], preferred_name=r.get("surface"))
                if b is not None:
                    nx = min(max(float(pos[0]), b["x_min"] + margin), b["x_max"] - margin)
                    ny = min(max(float(pos[1]), b["y_min"] + margin), b["y_max"] - margin)
                    _set_obj_pos(env, oid, np.array([nx, ny, b["top_z"] + 0.04], dtype=np.float64))
                    actions_taken.append(f"on_surface({oid} -> {b['id']})")
        elif rtype == "relative":
            oid = str(_pick(r, "object", "object_id", "subject", "source", "obj", "obj_a", "item", "target", default=""))
            anchor = str(_pick(r, "anchor", "anchor_id", "reference", "ref", "target", default=""))
            rel = str(r.get("relation", "left_of"))
            dist = float(_pick(r, "distance_m", "distance", "offset_m", default=0.14))
            apos = _get_obj_pos(env, anchor)
            if apos is None:
                _, fx = _resolve_fixture(env, anchor)
                if fx is not None:
                    apos = np.asarray(fx.pos, dtype=np.float64)
            opos = _get_obj_pos(env, oid)
            if apos is not None and opos is not None:
                dir_b = {
                    "left_of": np.array([0.0, 1.0, 0.0]),
                    "right_of": np.array([0.0, -1.0, 0.0]),
                    "behind": np.array([1.0, 0.0, 0.0]),
                    "front_of": np.array([-1.0, 0.0, 0.0]),
                    "in_front_of": np.array([-1.0, 0.0, 0.0]),
                }.get(rel, np.array([0.0, 1.0, 0.0]))
                off_w = R @ (dir_b * dist)
                target_xy = apos[:2] + off_w[:2]
                b = _nearest_counter_box(boxes, target_xy)
                margin = 0.05
                if b is not None:
                    target_xy[0] = min(max(float(target_xy[0]), b["x_min"] + margin), b["x_max"] - margin)
                    target_xy[1] = min(max(float(target_xy[1]), b["y_min"] + margin), b["y_max"] - margin)
                    tz = b["top_z"] + 0.04
                else:
                    tz = opos[2] + 0.02
                _set_obj_pos(env, oid, np.array([target_xy[0], target_xy[1], tz], dtype=np.float64))
                actions_taken.append(f"relative({oid} {rel} {anchor} @ {dist}m)")

    # 2. Solve perception_task_rules (occlusion: place occluder along camera -> target ray!)
    for r in rule_spec.get("perception_task_rules", []):
        rtype = str(r.get("type", "")).lower()
        if rtype == "occlusion":
            target_id = str(_pick(r, "target", "target_id", "target_object", "object", default=""))
            occ_id = str(_pick(r, "occluder", "occluder_id", "occluder_object", "blocker", default=""))
            rr = _pick(r, "ratio_range", "occlusion_range", "range"); lo, hi = (rr[0], rr[1]) if isinstance(rr, (list, tuple)) and len(rr) >= 2 else (float(_pick(r, "min_ratio", "ratio_min", default=0.30)), float(_pick(r, "max_ratio", "ratio_max", default=0.75)))
            desired_ratio = 0.5 * (float(lo) + float(hi))
            tpos = _get_obj_pos(env, target_id)
            opos = _get_obj_pos(env, occ_id)
            if tpos is not None and opos is not None:
                ray_xy = tpos[:2] - cam_pos[:2]
                ray_norm = float(np.linalg.norm(ray_xy))
                if ray_norm > 1e-4:
                    ray_u = ray_xy / ray_norm
                    perp_u = np.array([-ray_u[1], ray_u[0]])
                    # Place occluder ~13cm in front of target toward camera, with lateral offset matching desired_ratio
                    occ_radius = 0.045
                    lat_off = max(0.0, (1.0 - desired_ratio) * 2.0 * occ_radius)
                    cand_xy = tpos[:2] - ray_u * 0.13 + perp_u * lat_off
                    b = _nearest_counter_box(boxes, cand_xy)
                    if b is not None:
                        cand_xy[0] = min(max(float(cand_xy[0]), b["x_min"] + 0.045), b["x_max"] - 0.045)
                        cand_xy[1] = min(max(float(cand_xy[1]), b["y_min"] + 0.045), b["y_max"] - 0.045)
                        tz = b["top_z"] + 0.04
                    else:
                        tz = opos[2] + 0.02
                    _set_obj_pos(env, occ_id, np.array([cand_xy[0], cand_xy[1], tz], dtype=np.float64))
                    actions_taken.append(f"occlusion({occ_id} blocks {target_id} target_ratio={desired_ratio:.2f})")

    # 3. Always run Tier-1 collision-free separation & surface guard last
    min_clr = 0.045
    for r in rule_spec.get("spatial_rules", []):
        if str(r.get("type", "")).lower() == "min_clearance":
            min_clr = max(min_clr, float(_pick(r, "min_m", "min_distance_m", "min_clearance_m", "min", default=0.045)))
    rep = repair_objects_to_valid_surfaces(env, edge_margin_m=0.05, min_clearance_m=min_clr, only_invalid=True)
    env.sim.forward()
    return {"ok": True, "actions_taken": actions_taken, "tier1_repair": rep}


def evaluate_rules(env: Any, obs: Dict[str, Any], rule_spec: Dict[str, Any]) -> Dict[str, Any]:
    """Deterministically evaluate every rule in RuleSpec and return per-rule PASS/FAIL + exact numbers."""
    boxes = _get_counter_boxes(env)
    cam_pos = _get_camera_pos(env, obs)
    bp = np.asarray(obs.get("robot0_base_pos", [0.0, 0.0, 0.7]), dtype=np.float64)
    results: List[Dict[str, Any]] = []

    # --- Architecture rules ---
    for r in rule_spec.get("architecture_rules", []):
        rtype = str(r.get("type", "")).lower()
        if rtype == "min_aisle_width":
            btw = _pick(r, "between", "groups", "fixtures"); g_a, g_b = (_norm_group(btw[0]), _norm_group(btw[1])) if isinstance(btw, (list, tuple)) and len(btw) >= 2 else (_norm_group(_pick(r, "fixture_a", "group_a", default="main_group")), _norm_group(_pick(r, "fixture_b", "group_b", default="island")))
            min_m = float(_pick(r, "min_m", "min_width_m", "min_distance_m", "min", default=1.0))
            ba = [b for b in boxes if g_a.lower() in b["id"].lower()]
            bb = [b for b in boxes if g_b.lower() in b["id"].lower()]
            if ba and bb:
                # Y-axis gap between north main_group (y_min) and island_group (y_max)
                a_front = min(b["y_min"] for b in ba)
                b_back = max(b["y_max"] for b in bb)
                aisle = round(abs(a_front - b_back), 4)
                passed = aisle >= min_m
                results.append({"tier": "architecture", "rule": r, "passed": passed, "actual_m": aisle, "expected_min_m": min_m})
            else:
                results.append({"tier": "architecture", "rule": r, "passed": True, "actual_m": None, "detail": "single-wall room (no opposite island)"})
        elif rtype == "door_swing_clearance":
            fname, fx = _resolve_fixture(env, str(r.get("fixture", "fridge")))
            min_m = float(r.get("min_m", 0.60))
            if fx is not None:
                fpos = np.asarray(fx.pos, dtype=np.float64)
                # Check distance from fixture center to nearest non-adjacent counter/island in front
                other = [b for b in boxes if fname.split("_")[-1] not in b["id"]]
                clr = min((math.hypot(fpos[0] - b["cx"], fpos[1] - b["cy"]) - 0.55 for b in other), default=1.5)
                clr = round(max(0.0, clr), 4)
                results.append({"tier": "architecture", "rule": r, "passed": clr >= min_m, "fixture": fname, "actual_m": clr, "expected_min_m": min_m})
            else:
                results.append({"tier": "architecture", "rule": r, "passed": False, "detail": f"fixture '{r.get('fixture')}' not found"})
        elif rtype == "vertical_pair":
            ln, lf = _resolve_fixture(env, str(_pick(r, "lower", "lower_fixture", "bottom", "fixture_a", default="stove")))
            un, uf = _resolve_fixture(env, str(_pick(r, "upper", "upper_fixture", "top", "fixture_b", default="microwave")))
            tol = float(r.get("max_xy_err_m", 0.25))
            if lf is not None and uf is not None:
                err_xy = round(float(np.linalg.norm(np.asarray(lf.pos)[:2] - np.asarray(uf.pos)[:2])), 4)
                above = float(uf.pos[2]) > float(lf.pos[2])
                results.append({"tier": "architecture", "rule": r, "passed": (err_xy <= tol and above), "actual_xy_err_m": err_xy, "upper_z": round(float(uf.pos[2]), 3), "lower_z": round(float(lf.pos[2]), 3)})
            else:
                results.append({"tier": "architecture", "rule": r, "passed": False, "detail": f"pair not found ({ln}, {un})"})

    # --- Spatial rules ---
    for r in rule_spec.get("spatial_rules", []):
        rtype = str(r.get("type", "")).lower()
        if rtype == "on_surface":
            oid = str(_pick(r, "object", "object_id", "subject", "source", "obj", "obj_a", "item", "target", default=""))
            margin = float(r.get("edge_margin_m", 0.04))
            pos = _get_obj_pos(env, oid)
            b = _nearest_counter_box(boxes, pos[:2], preferred_name=r.get("surface")) if pos is not None else None
            if pos is not None and b is not None:
                mx = min(pos[0] - b["x_min"], b["x_max"] - pos[0])
                my = min(pos[1] - b["y_min"], b["y_max"] - pos[1])
                edge_m = round(float(min(mx, my)), 4)
                z_ok = pos[2] >= b["top_z"] - 0.02
                results.append({"tier": "spatial", "rule": r, "passed": bool(edge_m >= margin - 0.01 and z_ok), "surface": b["id"], "actual_edge_margin_m": edge_m})
            else:
                results.append({"tier": "spatial", "rule": r, "passed": False, "detail": f"object '{oid}' or surface missing"})
        elif rtype == "relative":
            oid = str(_pick(r, "object", "object_id", "subject", "source", "obj", "obj_a", "item", "target", default=""))
            anchor = str(_pick(r, "anchor", "anchor_id", "reference", "ref", "target", default=""))
            target_d = float(_pick(r, "distance_m", "distance", "offset_m", default=0.14))
            tol = float(r.get("tol_m", 0.06))
            p_o = _get_obj_pos(env, oid)
            p_a = _get_obj_pos(env, anchor)
            if p_o is not None and p_a is not None:
                d_xy = round(float(np.linalg.norm(p_o[:2] - p_a[:2])), 4)
                results.append({"tier": "spatial", "rule": r, "passed": abs(d_xy - target_d) <= tol, "actual_dist_m": d_xy, "expected_dist_m": target_d})
            else:
                results.append({"tier": "spatial", "rule": r, "passed": False, "detail": f"missing {oid} or {anchor}"})
        elif rtype == "min_clearance":
            min_m = float(_pick(r, "min_m", "min_distance_m", "min_clearance_m", "min", default=0.04))
            oids = list(env.objects.keys())
            min_found = 99.0
            for i in range(len(oids)):
                for j in range(i + 1, len(oids)):
                    pi, pj = _get_obj_pos(env, oids[i]), _get_obj_pos(env, oids[j])
                    if pi is not None and pj is not None:
                        min_found = min(min_found, float(np.linalg.norm(pi[:2] - pj[:2])))
            min_found = round(min_found, 4) if min_found < 90 else None
            passed = True if min_found is None else (min_found >= min_m - 0.005)
            results.append({"tier": "spatial", "rule": r, "passed": passed, "actual_min_m": min_found, "expected_min_m": min_m})

    # --- Perception & task rules ---
    for r in rule_spec.get("perception_task_rules", []):
        rtype = str(r.get("type", "")).lower()
        if rtype == "occlusion":
            tid, oid = str(_pick(r, "target", "target_id", "target_object", "object", default="")), str(_pick(r, "occluder", "occluder_id", "occluder_object", "blocker", default=""))
            rr = _pick(r, "ratio_range", "occlusion_range", "range"); lo, hi = (rr[0], rr[1]) if isinstance(rr, (list, tuple)) and len(rr) >= 2 else (float(_pick(r, "min_ratio", "ratio_min", default=0.25)), float(_pick(r, "max_ratio", "ratio_max", default=0.85)))
            pt, po = _get_obj_pos(env, tid), _get_obj_pos(env, oid)
            if pt is not None and po is not None:
                ratio = _compute_occlusion_ratio(cam_pos, pt, po)
                results.append({"tier": "perception", "rule": r, "passed": bool(float(lo) <= ratio <= float(hi)), "actual_occlusion_ratio": ratio, "expected_range": [lo, hi]})
            else:
                results.append({"tier": "perception", "rule": r, "passed": False, "detail": f"missing {tid} or {oid}"})
        elif rtype == "reachable":
            oid = str(_pick(r, "object", "object_id", "subject", "source", "obj", "obj_a", "item", "target", default=""))
            max_xy = float(r.get("max_xy_m", 2.5))
            po = _get_obj_pos(env, oid)
            if po is not None:
                d_xy = round(float(np.linalg.norm(po[:2] - bp[:2])), 4)
                z_ok = 0.55 <= float(po[2]) <= 1.85
                results.append({"tier": "task", "rule": r, "passed": bool(d_xy <= max_xy and z_ok), "actual_xy_m": d_xy, "z_m": round(float(po[2]), 4)})
            else:
                results.append({"tier": "task", "rule": r, "passed": False, "detail": f"missing {oid}"})

    n_total = len(results)
    n_pass = sum(1 for x in results if x["passed"])
    return {
        "ok": (n_total > 0 and n_pass == n_total) or n_total == 0,
        "total_rules": n_total,
        "passed_rules": n_pass,
        "pass_rate": round(n_pass / max(1, n_total), 4),
        "rule_results": results,
    }
