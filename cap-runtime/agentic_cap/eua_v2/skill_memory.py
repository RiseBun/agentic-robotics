"""Persistent Environment-Design & Modeling Skill Memory Bank for EUA 2.0.

Stores verified scene layouts, fixture configurations, hierarchical placements, and repair lessons
so EUA 2.0 accumulates experience across sessions instead of starting from scratch every time.
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any


class SkillMemoryBank:
    def __init__(self, path: str | Path):
        self.path = Path(path).resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            self._seed_defaults()

    def _seed_defaults(self) -> None:
        """Seed 2 foundational verified spatial-reachability lessons from prior Thor experiments."""
        defaults = [
            {
                "skill_id": "seed_panda_reach_envelope",
                "name": "Franka Panda Tabletop Reachable Envelope",
                "tags": ["panda", "reachability", "shelf", "drawer", "kitchen", "tabletop"],
                "description": (
                    "Verified Franka Panda tabletop reachable workspace: keep graspable objects within "
                    "x in [-0.14, 0.14]m, y in [-0.20, 0.20]m, z_above_table in [0.00, 0.26]m. "
                    "Place shelves at y in [0.14, 0.22] or x in [-0.16, 0.16] facing the robot so level_2 "
                    "(~0.22m above table) stays within 0.5mm Panda IK error."
                ),
                "verified_metrics": {"ik_err_mm": 0.065, "settled": True},
                "lessons": [
                    "Keep fixtures >= 12cm away from robot base (x > -0.25) and keep target objects inside x in [-0.12, 0.12], y in [-0.18, 0.18].",
                    "Never overlap object footprints; maintain >= 35mm XY surface clearance between manipulands.",
                ],
                "created_at": time.time(),
            },
            {
                "skill_id": "seed_hierarchical_3d_kitchen",
                "name": "Dual-Shelf + Sliding Drawer Kitchen Layout",
                "tags": ["shelf", "drawer", "mug", "plate", "kitchen", "hierarchical", "3d"],
                "description": (
                    "Verified non-flat 3D kitchen layout: shelf at (-0.10, 0.17) yaw=0 with mug on level_2 "
                    "and can on level_1; drawer_cabinet at (0.14, -0.14) yaw=0 with free rigid body inside drawer_interior; "
                    "plate at (0.04, 0.12) on table_top."
                ),
                "verified_metrics": {"settled": True, "all_reachable": True},
                "lessons": [
                    "Objects inside drawer_interior remain free rigid bodies (real contact/friction, no weld).",
                    "Always verify physics + reachability after placing objects on shelf level_2.",
                ],
                "created_at": time.time(),
            },
        ]
        self.path.write_text(json.dumps(defaults, indent=2, ensure_ascii=False), encoding="utf-8")

    def _load(self) -> list[dict[str, Any]]:
        try:
            return json.loads(self.path.read_text(encoding="utf-8"))
        except Exception:
            return []

    def search(self, query: str, top_k: int = 3) -> list[dict[str, Any]]:
        items = self._load()
        q_tokens = set(re.findall(r"[a-z0-9_]+|[一-鿿]+", query.lower()))
        scored = []
        for it in items:
            blob = " ".join([
                str(it.get("name", "")),
                " ".join(it.get("tags", [])),
                str(it.get("description", "")),
                " ".join(it.get("lessons", [])),
            ]).lower()
            b_tokens = set(re.findall(r"[a-z0-9_]+|[一-鿿]+", blob))
            overlap = len(q_tokens & b_tokens)
            # Also partial substring bonus for Chinese / compound terms
            sub_bonus = sum(1 for tok in q_tokens if len(tok) >= 2 and tok in blob)
            scored.append((overlap * 2 + sub_bonus, it))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [it for _, it in scored[:top_k]]

    def save(
        self,
        name: str,
        description: str,
        tags: list[str],
        lessons: list[str],
        world_summary: dict[str, Any],
        verified_metrics: dict[str, Any],
    ) -> dict[str, Any]:
        items = self._load()
        entry = {
            "skill_id": f"skill_{int(time.time())}_{len(items)}",
            "name": name,
            "tags": tags,
            "description": description,
            "lessons": lessons,
            "world_summary": world_summary,
            "verified_metrics": verified_metrics,
            "created_at": time.time(),
        }
        items.append(entry)
        self.path.write_text(json.dumps(items, indent=2, ensure_ascii=False), encoding="utf-8")
        return entry
