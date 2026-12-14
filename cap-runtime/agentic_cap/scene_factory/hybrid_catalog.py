"""Unified Hybrid Asset Engine: merges LIBERO scanned assets, NVIDIA Lightwheel kitchen props,
and dynamically generated Procedural Geometry assets under one `AssetSpec` registry."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from .asset_catalog import load_catalog
from .asset_spec import AssetSpec
from .kitchen import prepare


class HybridAssetEngine:
    """Single source of truth for all scene assets (scanned + kitchen + procedural)."""

    def __init__(self, libero_assets_root: str | Path, work_dir: str | Path):
        self.libero_root = Path(libero_assets_root).resolve()
        self.work_dir = Path(work_dir).resolve()
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self._catalog: dict[str, dict[str, Any]] = {}
        self._specs: dict[str, AssetSpec] = {}
        self._load_libero_base()

    def _load_libero_base(self) -> None:
        if not self.libero_root.exists():
            return
        base = load_catalog(self.libero_root)
        for name, entry in base.items():
            spec = AssetSpec(
                id=name,
                source="libero_scanned",
                role=entry["role"],
                visual_name=entry["visual_name"],
                xml_path=entry["xml_path"],
                bounds=entry["bounds"],
                radius=entry["radius"],
                canonical_quat=entry.get("canonical_quat", [1.0, 0.0, 0.0, 0.0]),
                canonical_up_local=entry.get("canonical_up_local", [0.0, 0.0, 1.0]),
                containment_site=entry.get("containment_site"),
                provenance={"library": "LIBERO", "xml_path": entry["xml_path"]},
            )
            self.register(spec)

    def register(self, spec: AssetSpec) -> dict[str, Any]:
        entry = spec.to_catalog_entry()
        self._specs[spec.id] = spec
        self._catalog[spec.id] = entry
        return entry

    def load_nvidia_kitchen_prop(self, kitchen_root: str | Path, prop_name: str) -> dict[str, Any]:
        matches = list(Path(kitchen_root).glob(f"*/{prop_name}/model.xml"))
        if not matches:
            raise FileNotFoundError(f"NVIDIA Kitchen prop not found: {prop_name}")
        prepared = prepare(matches[0], self.work_dir / f"{prop_name}.xml")
        spec = AssetSpec(
            id=prop_name,
            source="nvidia_kitchen",
            role="distractor",
            visual_name=prop_name.lower(),
            xml_path=prepared["xml_path"],
            bounds=prepared["bounds"],
            radius=prepared["radius"],
            kitchen_mesh=True,
            provenance={"library": "NVIDIA PhysicalAI Kitchen (Lightwheel)", "license": "CC BY 4.0"},
        )
        return self.register(spec)

    @property
    def catalog(self) -> dict[str, dict[str, Any]]:
        return self._catalog

    def get_spec(self, asset_id: str) -> AssetSpec:
        return self._specs[asset_id]

    def summary(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for s in self._specs.values():
            counts[s.source] = counts.get(s.source, 0) + 1
        return counts
