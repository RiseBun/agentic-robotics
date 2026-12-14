"""Typed, Zero-Privilege-Leakage Interaction Protocol between EUA (Environment-Use Agent)
and RUA (Robot-Use Agent) / Student Policies.

Formalizes:
  1. EnvContract (EUA -> RUA): validated scene + curriculum intent (zero simulator GT leaked to RUA)
  2. ExecutionOutcome (RUA / Student -> Independent Verifier -> EUA): structured outcome & failure phase
  3. RegretQuadrant (PAIRED-for-Manipulation): U(e) = P_teacher(succ|e) - P_student(succ|e)
  4. CausalAttributionReport (Physical Counterfactual Interventions): delta_P(factor_i)
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any


class RegretQuadrant(str, Enum):
    MASTERED = "mastered"                       # Teacher PASS, Student PASS -> retain replay only
    HIGH_REGRET_TARGET = "high_regret_target"   # Teacher PASS, Student FAIL -> priority learning frontier!
    UNSOLVABLE_OR_TOO_HARD = "unsolvable"       # Teacher FAIL, Student FAIL -> filter out / diagnose
    TEACHER_GAP = "teacher_gap"                 # Teacher FAIL, Student PASS -> flag RUA improvement


@dataclass
class EnvContract:
    scene_id: str
    scene_spec_path: str
    task_language: str
    seed: int
    curriculum_level: int
    targeted_hypothesis: str
    collection_mode: str  # "rua_live" | "mimic_fast" | "paired_eval"
    recovery_prob: float = 0.35
    physics_validated: bool = False
    preflight_stats: dict[str, Any] = field(default_factory=dict)
    fixtures: list[str] = field(default_factory=list)
    procedural_assets: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ExecutionOutcome:
    scene_id: str
    actor: str  # "rua_v3" | "mimic_teacher" | "student_act"
    seed: int
    offline_success: bool
    public_claimed_success: bool | None = None
    false_completion: bool = False
    steps: int = 0
    wall_sec: float = 0.0
    decisions: int | None = None
    failure_phase: str = "success"
    trajectory_h5: str | None = None
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def classify_regret_quadrant(
    teacher_sr: float,
    student_sr: float,
    *,
    pass_thresh: float = 0.5,
) -> tuple[RegretQuadrant, float]:
    """PAIRED-for-Manipulation utility U(e) = P_teacher(succ|e) - P_student(succ|e)."""
    regret = round(float(teacher_sr) - float(student_sr), 4)
    t_ok = teacher_sr >= pass_thresh
    s_ok = student_sr >= pass_thresh
    if t_ok and s_ok:
        return RegretQuadrant.MASTERED, regret
    if t_ok and not s_ok:
        return RegretQuadrant.HIGH_REGRET_TARGET, regret
    if not t_ok and not s_ok:
        return RegretQuadrant.UNSOLVABLE_OR_TOO_HARD, regret
    return RegretQuadrant.TEACHER_GAP, regret


@dataclass
class CounterfactualResult:
    factor: str
    intervention: str
    fork_scene_spec: str
    base_success_rate: float
    fork_success_rate: float
    causal_effect_delta: float  # P(succ | do(factor=nominal)) - P(succ | original_failed_scene)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CausalAttributionReport:
    failed_scene_id: str
    failed_scene_spec: str
    baseline_sr: float
    interventions: list[CounterfactualResult]
    dominant_causal_factor: str
    dominant_causal_delta: float
    recommended_action: str

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["interventions"] = [x.to_dict() for x in self.interventions]
        return d
