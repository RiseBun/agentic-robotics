#!/usr/bin/env python3
"""Dynamic Task Verifier & Live Physics/Lighting Editor for EUA 3.3 From-Scratch Rooms.

Enables ANY from-scratch custom room compiled by `room_compiler.py` (without a preset
RoboCasa task class) to:
  1. Dynamically mutate object mass, inertia, friction, and scene lighting live in MuJoCo.
  2. Bind declarative TaskSpec goals (inside, on_top, door_state, near) and evaluate them
     deterministically against live MuJoCo 3D geometry & joint states.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


def _resolve_obj_pos(env: Any, oid: str) -> Optional[np.ndarray]:
    obj = env.objects.get(oid)
    if obj is None:
        return None
    try:
        bid = env.sim.model.body_name2id(obj.root_body)
        return np.array(env.sim.data.body_xpos[bid], dtype=np.float64).copy()
    except Exception:
        return None


def _resolve_fixture(env: Any, query: str) -> Tuple[Optional[str], Optional[Any]]:
    if query in env.fixtures:
        return query, env.fixtures[query]
    q = query.lower()
    for k, fx in env.fixtures.items():
        if q in k.lower() or q in fx.__class__.__name__.lower():
            return k, fx
    return None, None


def _get_fixture_door_fraction(env: Any, fx_name: str, fx: Any) -> Optional[float]:
    try:
        st = fx.get_door_state(env)
        if isinstance(st, dict) and st:
            vals = [float(v) for v in st.values() if isinstance(v, (int, float))]
            if vals:
                return float(np.mean(vals))
    except Exception:
        pass
    m, d = env.sim.model, env.sim.data
    fracs = []
    for j in range(m.njnt):
        jname = m.joint_id2name(j) or ""
        if fx_name in jname and m.jnt_type[j] in (2, 3):
            qadr = m.jnt_qposadr[j]
            lo, hi = float(m.jnt_range[j][0]), float(m.jnt_range[j][1])
            if hi > lo + 1e-6:
                fracs.append(float((d.qpos[qadr] - lo) / (hi - lo)))
    return float(np.mean(fracs)) if fracs else None


def set_live_physics(
    env: Any,
    target_id: str,
    mass_kg: Optional[float] = None,
    friction: Optional[float] = None,
    damping: Optional[float] = None,
) -> Dict[str, Any]:
    """Mutate mass (with proportional inertia scaling), geom friction, or joint damping live in MuJoCo."""
    m = env.sim.model
    changes: Dict[str, Any] = {"target_id": target_id}

    # Check movable object first, then fixture
    obj = env.objects.get(target_id)
    if obj is not None:
        bid = m.body_name2id(obj.root_body)
        old_mass = float(m.body_mass[bid])
        if mass_kg is not None and mass_kg > 1e-4:
            scale = float(mass_kg) / max(1e-5, old_mass)
            m.body_mass[bid] = float(mass_kg)
            m.body_inertia[bid] = m.body_inertia[bid] * scale
            changes["mass_kg"] = {"before": round(old_mass, 4), "after": round(float(m.body_mass[bid]), 4)}
        # Update all geoms belonging to this body (or matching root prefix)
        prefix = obj.root_body.replace("_main", "")
        gids = [g for g in range(m.ngeom) if m.geom_bodyid[g] == bid or prefix in (m.geom_id2name(g) or "")]
        if friction is not None and gids:
            old_f = float(m.geom_friction[gids[0]][0])
            for g in gids:
                m.geom_friction[g][0] = float(friction)
            changes["friction"] = {"before": round(old_f, 4), "after": round(float(friction), 4), "geoms_updated": len(gids)}
        if damping is not None and getattr(obj, "joints", None):
            jid = m.joint_name2id(obj.joints[0])
            dadr = m.jnt_dofadr[jid]
            old_d = float(m.dof_damping[dadr])
            m.dof_damping[dadr : dadr + 6] = float(damping)
            changes["damping"] = {"before": round(old_d, 4), "after": round(float(damping), 4)}
        env.sim.forward()
        return {"ok": True, **changes}

    fname, fx = _resolve_fixture(env, target_id)
    if fx is not None and fname is not None:
        gids = [g for g in range(m.ngeom) if fname in (m.geom_id2name(g) or "")]
        if friction is not None and gids:
            old_f = float(m.geom_friction[gids[0]][0])
            for g in gids:
                m.geom_friction[g][0] = float(friction)
            changes["resolved_fixture"] = fname
            changes["friction"] = {"before": round(old_f, 4), "after": round(float(friction), 4), "geoms_updated": len(gids)}
            env.sim.forward()
            return {"ok": True, **changes}
        return {"ok": False, "error": f"No geoms matched or no friction specified for fixture '{fname}'"}

    return {"ok": False, "error": f"Target '{target_id}' not found in objects or fixtures."}


def set_live_lighting(
    env: Any,
    intensity: Optional[float] = None,
    ambient: Optional[float] = None,
    color_rgb: Optional[List[float]] = None,
    light_pos_offset: Optional[List[float]] = None,
) -> Dict[str, Any]:
    """Mutate scene lighting diffuse intensity, ambient level, tint RGB, and light position live in MuJoCo."""
    m = env.sim.model
    nlight = int(m.nlight)
    if nlight == 0:
        return {"ok": False, "error": "Scene has 0 lights in MuJoCo model."}

    before_diff = [round(float(v), 3) for v in m.light_diffuse[0]]
    before_amb = [round(float(v), 3) for v in m.light_ambient[0]]
    tint = np.asarray(color_rgb if (color_rgb and len(color_rgb) == 3) else [1.0, 1.0, 1.0], dtype=np.float64)

    for i in range(nlight):
        if intensity is not None:
            m.light_diffuse[i] = np.clip(tint * float(intensity), 0.05, 1.8)
        elif color_rgb and len(color_rgb) == 3:
            mag = float(np.linalg.norm(m.light_diffuse[i])) / math.sqrt(3.0)
            m.light_diffuse[i] = np.clip(tint * max(0.25, mag), 0.05, 1.8)
        if ambient is not None:
            m.light_ambient[i] = np.clip(tint * float(ambient), 0.02, 1.0)
        if light_pos_offset and len(light_pos_offset) == 3:
            m.light_pos[i] = m.light_pos[i] + np.asarray(light_pos_offset, dtype=np.float64)

    env.sim.forward()
    return {
        "ok": True,
        "lights_updated": nlight,
        "diffuse_0": {"before": before_diff, "after": [round(float(v), 3) for v in m.light_diffuse[0]]},
        "ambient_0": {"before": before_amb, "after": [round(float(v), 3) for v in m.light_ambient[0]]},
    }


def evaluate_task_spec(env: Any, task_spec: Dict[str, Any], custom_furniture: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Deterministically evaluate a declarative TaskSpec (1 or more goal predicates) on any live room."""
    goals = task_spec.get("goals") or []
    results: List[Dict[str, Any]] = []

    for g in goals:
        pred = str(g.get("predicate", "inside")).lower()
        if pred in ("inside", "on_top"):
            oid = str(g.get("object") or g.get("object_id") or "")
            cname = str(g.get("container") or g.get("target") or g.get("fixture") or "")
            opos = _resolve_obj_pos(env, oid)
            fname, fx = _resolve_fixture(env, cname)
            cfx = None
            if fx is None and custom_furniture:
                ql = cname.lower()
                for ck, cv in custom_furniture.items():
                    if ql == ck.lower() or ql in ck.lower() or ql in str(cv.get("type", "")).lower():
                        fname, cfx = ck, cv
                        break
            if opos is None or (fx is None and cfx is None):
                results.append({"goal": g, "passed": False, "detail": f"missing object={oid} or fixture={cname}"})
                continue
            if fx is not None:
                fpos = np.asarray(fx.pos, dtype=np.float64)
                fsize = np.asarray(fx.size, dtype=np.float64)
                rot = float(getattr(fx, "rot", 0.0))
            else:
                # Custom non-kitchen furniture: pos is at floor z=0, size is [W, D, H]
                fsize = np.asarray(cfx["size"], dtype=np.float64)
                fpos = np.array([cfx["pos"][0], cfx["pos"][1], fsize[2] * 0.5], dtype=np.float64)
                rot = math.radians(float(cfx.get("yaw_deg", 0.0)))
            if abs(math.sin(rot)) > 0.7:
                hx, hy = fsize[1] / 2.0, fsize[0] / 2.0
            else:
                hx, hy = fsize[0] / 2.0, fsize[1] / 2.0
            in_xy = (abs(opos[0] - fpos[0]) <= hx + 0.04) and (abs(opos[1] - fpos[1]) <= hy + 0.04)
            if pred == "inside":
                z_lo = fpos[2] - fsize[2] * 0.65
                z_hi = fpos[2] + fsize[2] * 0.75
                z_ok = z_lo <= opos[2] <= z_hi
            else:  # on_top
                top_z = fpos[2] + fsize[2] * 0.5
                z_ok = (top_z - 0.04) <= opos[2] <= (top_z + 0.28)
            passed = bool(in_xy and z_ok)
            results.append({
                "goal": g,
                "passed": passed,
                "resolved_fixture": fname,
                "obj_pos": [round(float(v), 4) for v in opos],
                "fixture_pos": [round(float(v), 4) for v in fpos],
                "in_xy": bool(in_xy),
                "z_ok": bool(z_ok),
            })
        elif pred == "door_state":
            cname = str(g.get("fixture") or g.get("target") or "")
            fname, fx = _resolve_fixture(env, cname)
            if fx is None or fname is None:
                results.append({"goal": g, "passed": False, "detail": f"fixture '{cname}' not found"})
                continue
            frac = _get_fixture_door_fraction(env, fname, fx)
            if frac is None:
                results.append({"goal": g, "passed": False, "detail": f"fixture '{fname}' not articulated"})
                continue
            min_f = float(g.get("min_fraction", 0.0))
            max_f = float(g.get("max_fraction", 1.0))
            results.append({"goal": g, "passed": bool(min_f <= frac <= max_f), "fixture": fname, "actual_fraction": round(frac, 4)})
        elif pred == "near":
            oid = str(g.get("object") or "")
            tid = str(g.get("target") or "")
            max_d = float(g.get("max_dist_m", 0.18))
            po = _resolve_obj_pos(env, oid)
            pt = _resolve_obj_pos(env, tid)
            if pt is None:
                _, fx = _resolve_fixture(env, tid)
                if fx is not None:
                    pt = np.asarray(fx.pos, dtype=np.float64)
            if po is None or pt is None:
                results.append({"goal": g, "passed": False, "detail": f"missing {oid} or {tid}"})
                continue
            d_xy = round(float(np.linalg.norm(po[:2] - pt[:2])), 4)
            results.append({"goal": g, "passed": bool(d_xy <= max_d), "actual_dist_m": d_xy, "max_dist_m": max_d})
        else:
            results.append({"goal": g, "passed": False, "detail": f"unknown predicate '{pred}'"})

    n_tot = len(results)
    n_ok = sum(1 for r in results if r["passed"])
    return {
        "ok": n_tot > 0 and n_ok == n_tot,
        "language": task_spec.get("language", ""),
        "passed_goals": n_ok,
        "total_goals": n_tot,
        "goal_results": results,
    }
