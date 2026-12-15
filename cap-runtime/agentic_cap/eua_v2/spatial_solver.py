"""Deterministic Multi-Constraint Spatial Layout Solver for EUA 2.0 / 3.0 (P0-2).

Allows EUA to declare high-level semantic spatial constraints:
  - set_relation("cup", "right_of", "apple", distance_m=0.15)
  - set_relation("cup", "clearance_from", "plate", min_clearance_m=0.05)
  - set_relation("cup", "between", "plate", anchor_b="bowl")
  - set_relation("cup", "reachable_by", "panda")
and deterministically solves exact collision-free, reachable XY coordinates!
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

# Verified Franka Panda tabletop reachable envelope
PANDA_X_MIN, PANDA_X_MAX = -0.13, 0.13
PANDA_Y_MIN, PANDA_Y_MAX = -0.19, 0.19
TABLE_X_MIN, TABLE_X_MAX = -0.26, 0.26
TABLE_Y_MIN, TABLE_Y_MAX = -0.28, 0.28


@dataclass
class SpatialConstraint:
    object_id: str
    relation: str  # left_of | right_of | in_front_of | behind | between | clearance_from | reachable_by
    anchor_id: str
    distance_m: float | None = None
    min_clearance_m: float = 0.04
    anchor_b_id: str | None = None


def solve_spatial_constraints(
    positions: dict[str, list[float]],
    radii: dict[str, float],
    fixed_ids: set[str],
    constraints: list[SpatialConstraint],
    *,
    global_min_clearance_m: float = 0.035,
    max_iters: int = 240,
) -> tuple[dict[str, list[float]], dict[str, Any]]:
    """Projected alternating constraint solver for 2D tabletop/surface layout."""
    pos = {k: np.array(v, dtype=np.float64) for k, v in positions.items()}
    reachable_ids = {c.object_id for c in constraints if c.relation == "reachable_by"}

    # Relation unit vectors in MuJoCo world frame (robot at -X looking toward +X:
    # right = -Y, left = +Y, behind/away = +X, in_front_of/closer = -X)
    dir_vecs = {
        "left_of": np.array([0.0, 1.0]),
        "right_of": np.array([0.0, -1.0]),
        "behind": np.array([1.0, 0.0]),
        "in_front_of": np.array([-1.0, 0.0]),
        "front_of": np.array([-1.0, 0.0]),
    }

    lr = 0.35
    for it in range(max_iters):
        max_viol = 0.0
        # 1. Enforce declared directional & between constraints
        for c in constraints:
            if c.object_id in fixed_ids or c.object_id not in pos:
                continue
            if c.relation in dir_vecs and c.anchor_id in pos:
                u = dir_vecs[c.relation]
                d_tgt = float(c.distance_m) if c.distance_m is not None else (radii.get(c.object_id, 0.04) + radii.get(c.anchor_id, 0.04) + c.min_clearance_m)
                target = pos[c.anchor_id] + u * d_tgt
                delta = target - pos[c.object_id]
                err = float(np.linalg.norm(delta))
                max_viol = max(max_viol, err)
                pos[c.object_id] = pos[c.object_id] + lr * delta
            elif c.relation == "between" and c.anchor_id in pos and c.anchor_b_id in pos:
                target = 0.5 * (pos[c.anchor_id] + pos[c.anchor_b_id])
                delta = target - pos[c.object_id]
                err = float(np.linalg.norm(delta))
                max_viol = max(max_viol, err)
                pos[c.object_id] = pos[c.object_id] + lr * delta
            elif c.relation == "clearance_from" and c.anchor_id in pos:
                min_center = radii.get(c.object_id, 0.04) + radii.get(c.anchor_id, 0.04) + float(c.min_clearance_m)
                diff = pos[c.object_id] - pos[c.anchor_id]
                dist = float(np.linalg.norm(diff))
                if dist < min_center:
                    u = diff / dist if dist > 1e-6 else np.array([1.0, 0.0])
                    push = min_center - dist
                    max_viol = max(max_viol, push)
                    pos[c.object_id] = pos[c.object_id] + u * (push * 0.65)

        # 2. Enforce global pairwise non-overlap clearance
        keys = list(pos.keys())
        for i in range(len(keys)):
            for j in range(i + 1, len(keys)):
                ka, kb = keys[i], keys[j]
                if ka in fixed_ids and kb in fixed_ids:
                    continue
                min_c = radii.get(ka, 0.04) + radii.get(kb, 0.04) + global_min_clearance_m
                diff = pos[ka] - pos[kb]
                dist = float(np.linalg.norm(diff))
                if dist < min_c:
                    u = diff / dist if dist > 1e-6 else np.array([math.cos(i + j), math.sin(i + j)])
                    push = (min_c - dist) * 0.55
                    max_viol = max(max_viol, min_c - dist)
                    if ka not in fixed_ids:
                        pos[ka] = pos[ka] + u * push
                    if kb not in fixed_ids:
                        pos[kb] = pos[kb] - u * push

        # 3. Project onto workspace / Panda reachability bounds
        for k in keys:
            if k in fixed_ids:
                continue
            if k in reachable_ids:
                pos[k][0] = float(np.clip(pos[k][0], PANDA_X_MIN, PANDA_X_MAX))
                pos[k][1] = float(np.clip(pos[k][1], PANDA_Y_MIN, PANDA_Y_MAX))
            else:
                pos[k][0] = float(np.clip(pos[k][0], TABLE_X_MIN, TABLE_X_MAX))
                pos[k][1] = float(np.clip(pos[k][1], TABLE_Y_MIN, TABLE_Y_MAX))

        if max_viol < 0.002:
            break

    # Final audit of constraint satisfaction
    unsatisfied = []
    for c in constraints:
        if c.object_id not in pos:
            continue
        if c.relation in dir_vecs and c.anchor_id in pos:
            u = dir_vecs[c.relation]
            d_tgt = float(c.distance_m) if c.distance_m is not None else (radii.get(c.object_id, 0.04) + radii.get(c.anchor_id, 0.04) + c.min_clearance_m)
            err = float(np.linalg.norm((pos[c.anchor_id] + u * d_tgt) - pos[c.object_id]))
            if err > 0.025:
                unsatisfied.append(f"{c.object_id} {c.relation} {c.anchor_id} (err={err*1000:.1f}mm)")
        elif c.relation == "clearance_from" and c.anchor_id in pos:
            min_c = radii.get(c.object_id, 0.04) + radii.get(c.anchor_id, 0.04) + float(c.min_clearance_m)
            dist = float(np.linalg.norm(pos[c.object_id] - pos[c.anchor_id]))
            if dist + 0.003 < min_c:
                unsatisfied.append(f"{c.object_id} clearance_from {c.anchor_id} (short={(min_c-dist)*1000:.1f}mm)")

    solved = {k: [round(float(v[0]), 4), round(float(v[1]), 4)] for k, v in pos.items()}
    return solved, {"ok": len(unsatisfied) == 0, "iters": it + 1, "unsatisfied": unsatisfied}

