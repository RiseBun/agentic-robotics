"""Self-Growing Learned Skill Library for Dual-System (Fast S1 Policy + Slow S2 Agent) Robotics.

Stores distilled 20Hz vision-conditioned motor skills (ACT / Diffusion checkpoints), matches tasks
by natural language description, caches models on GPU, and logs non-privileged runtime outcomes
(fast passes + OOD slow-brain fallbacks) into a failure inbox for background flywheel upgrades.
"""
from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np


def _tokenize(text: str) -> set[str]:
    stop = {"the", "a", "an", "and", "it", "to", "in", "on", "from", "of", "at", "up", "into", "onto"}
    toks = re.findall(r"[a-z0-9]+", (text or "").lower())
    return {t for t in toks if len(t) > 1 and t not in stop}


class SkillLibrary:
    """Persistent registry of learned 20Hz motor skills + lazy GPU model cache."""

    def __init__(self, registry_path: str | Path):
        self.path = Path(registry_path).resolve()
        self.inbox_path = self.path.parent / "runtime_failure_inbox.jsonl"
        self._skills: dict[str, dict[str, Any]] = {}
        self._model_cache: dict[str, tuple[Any, dict[str, Any], Any]] = {}
        self.reload()

    def reload(self) -> None:
        self._skills = {}
        if not self.path.exists():
            return
        data = json.loads(self.path.read_text(encoding="utf-8"))
        entries = data.get("skills", []) if isinstance(data, dict) else data
        for item in entries:
            sid = str(item.get("skill_id") or "").strip()
            if sid:
                self._skills[sid] = dict(item)

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"schema_version": "skill_library_v1", "skills": list(self._skills.values())}
        self.path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def skill_ids(self) -> list[str]:
        return sorted(self._skills.keys())

    def get(self, skill_id: str) -> dict[str, Any] | None:
        return self._skills.get(skill_id)

    def match(self, task_language: str, suite: str | None = None, min_overlap: float = 0.55) -> list[dict[str, Any]]:
        """Return candidate learned skills matching the task description (strictly language-only, zero GT)."""
        q_toks = _tokenize(task_language)
        if not q_toks:
            return []
        matches = []
        for sid, sk in self._skills.items():
            desc_toks = _tokenize(sk.get("description", ""))
            if not desc_toks:
                continue
            inter = len(q_toks & desc_toks)
            score = inter / float(max(1, min(len(q_toks), len(desc_toks))))
            # Slight bonus if suite family matches (e.g. libero_spatial / libero_spatial_swap)
            sk_suite = str(sk.get("suite") or "")
            if suite and sk_suite and (suite == sk_suite or suite.startswith(sk_suite)):
                score += 0.05
            if score >= min_overlap:
                st = sk.get("stats") or {}
                matches.append({
                    "skill_id": sid,
                    "description": sk.get("description", ""),
                    "arch": sk.get("arch", "act"),
                    "match_score": round(min(1.0, score), 3),
                    "version": st.get("version", "v1"),
                    "avg_wall_sec": st.get("avg_wall_sec"),
                    "offline_unseen_sr": st.get("offline_unseen_sr"),
                    "target_query": sk.get("target_query"),
                    "dest_query": sk.get("dest_query"),
                    "goal_predicate": sk.get("goal_predicate", "on"),
                })
        matches.sort(key=lambda x: x["match_score"], reverse=True)
        return matches

    def load_policy(self, skill_id: str):
        """Lazy-load and cache the PyTorch student checkpoint on CUDA/CPU."""
        if skill_id in self._model_cache:
            return self._model_cache[skill_id]
        sk = self._skills.get(skill_id)
        if sk is None:
            raise KeyError(f"Unknown skill_id {skill_id!r}")
        ckpt_path = Path(sk["ckpt_path"]).resolve()
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Skill checkpoint not found: {ckpt_path}")

        import torch

        scripts_linux = Path(__file__).resolve().parents[2] / "scripts" / "linux"
        if str(scripts_linux) not in sys.path:
            sys.path.insert(0, str(scripts_linux))
        from student_policy import build_student_policy

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ckpt = torch.load(str(ckpt_path), map_location=device, weights_only=False)
        model = build_student_policy(
            ckpt["arch"],
            state_dim=int(ckpt["state_dim"]),
            action_dim=int(ckpt["action_dim"]),
            horizon=int(ckpt["horizon"]),
        ).to(device)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()
        self._model_cache[skill_id] = (model, ckpt, device)
        return model, ckpt, device

    def record_runtime_outcome(
        self,
        skill_id: str,
        *,
        verified_ok: bool,
        wall_sec: float,
        steps: int,
        failure_phase: str,
        suite: str = "",
        task_ref: str = "",
        seed: int = -1,
        proprio_diag: dict[str, Any] | None = None,
    ) -> None:
        sk = self._skills.get(skill_id)
        if sk is not None:
            st = sk.setdefault("stats", {})
            st["runtime_calls"] = int(st.get("runtime_calls", 0)) + 1
            if verified_ok:
                st["runtime_verified_passes"] = int(st.get("runtime_verified_passes", 0)) + 1
            else:
                st["runtime_fallbacks"] = int(st.get("runtime_fallbacks", 0)) + 1
            try:
                self.save()
            except Exception:
                pass

        if not verified_ok:
            event = {
                "ts": round(time.time(), 2),
                "skill_id": skill_id,
                "suite": suite,
                "task_ref": task_ref,
                "seed": seed,
                "wall_sec": round(float(wall_sec), 2),
                "steps": int(steps),
                "failure_phase": failure_phase,
                "proprio_diag": proprio_diag or {},
            }
            try:
                self.inbox_path.parent.mkdir(parents=True, exist_ok=True)
                with self.inbox_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(event) + "\n")
            except Exception:
                pass
