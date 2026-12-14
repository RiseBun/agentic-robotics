"""Unified AssetSpec contract guaranteeing visual-physics consistency across
LIBERO scanned assets, NVIDIA Lightwheel assets, Procedural assets, and Image2Sim assets."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


MATERIAL_DENSITY_KG_M3 = {
    "ceramic": 2300.0,
    "wood": 680.0,
    "metal": 2700.0,
    "plastic": 1150.0,
    "cardboard": 450.0,
    "glass": 2400.0,
}

MATERIAL_FRICTION = {
    "ceramic": [0.75, 0.005, 0.0001],
    "wood": [0.85, 0.005, 0.0001],
    "metal": [0.55, 0.005, 0.0001],
    "plastic": [0.65, 0.005, 0.0001],
    "cardboard": [0.90, 0.005, 0.0001],
    "glass": [0.50, 0.005, 0.0001],
}


@dataclass
class AssetSpec:
    id: str
    source: str  # "libero_scanned" | "nvidia_kitchen" | "procedural" | "image2sim"
    role: str  # "graspable" | "support" | "container" | "distractor"
    visual_name: str
    xml_path: str
    bounds: list[list[float]]  # [[xmin, ymin, zmin], [xmax, ymax, zmax]]
    radius: float
    canonical_quat: list[float] = field(default_factory=lambda: [1.0, 0.0, 0.0, 0.0])
    canonical_up_local: list[float] = field(default_factory=lambda: [0.0, 0.0, 1.0])
    geometry: dict[str, Any] = field(default_factory=dict)
    material: dict[str, Any] = field(default_factory=dict)
    dynamics: dict[str, Any] = field(default_factory=dict)
    articulation: dict[str, Any] = field(default_factory=lambda: {"type": "rigid", "joints": []})
    affordance: dict[str, Any] = field(default_factory=dict)
    provenance: dict[str, Any] = field(default_factory=dict)
    validation: dict[str, Any] = field(default_factory=lambda: {"settled": False, "graspable_verified": False})
    containment_site: str | None = None
    kitchen_mesh: bool = False

    def to_catalog_entry(self) -> dict[str, Any]:
        """Convert to backward-compatible scene_factory catalog entry with full AssetSpec metadata."""
        d = asdict(self)
        if not self.containment_site:
            d.pop("containment_site", None)
        return d
