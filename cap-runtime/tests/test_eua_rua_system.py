import json
import tempfile
import unittest
from pathlib import Path

from agentic_cap.eua_engine import StatefulSceneEditor, create_counterfactual_forks
from agentic_cap.eua_rua_protocol import (
    EnvContract,
    RegretQuadrant,
    classify_regret_quadrant,
)
from agentic_cap.eua_rua_coordinator import run_counterfactual_attribution
from agentic_cap.scene_factory.pipeline import ASSETS
from agentic_cap.scene_factory.procedural_assets import (
    create_drawer_cabinet,
    create_partition_wall,
    create_shelf,
)


class EuaRuaSystemTests(unittest.TestCase):
    def test_nonflat_3d_fixtures_and_articulated_drawer_xml(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            shelf = create_shelf(td, name="s1", width=0.22, depth=0.12, tier_height=0.10)
            part = create_partition_wall(td, name="p1", width=0.20, thickness=0.018, height=0.09)
            cab = create_drawer_cabinet(td, name="c1", width=0.20, depth=0.16, height=0.13)

            for sp in (shelf, part, cab):
                self.assertEqual(sp.role, "fixture")
                self.assertTrue(Path(sp.xml_path).exists())
            cab_xml = Path(cab.xml_path).read_text(encoding="utf-8")
            self.assertIn('type="slide"', cab_xml)
            self.assertEqual(cab.articulation["type"], "prismatic")

    def test_stateful_editor_checkpoint_rollback(self):
        with tempfile.TemporaryDirectory() as td:
            ed = StatefulSceneEditor(ASSETS, td, seed=5)
            ed.target_id = "akita_black_bowl"
            ed.destination_id = "plate"
            cp = ed.checkpoint()
            ed.add_fixture({"tool": "create_shelf", "name": "sh", "world_xy": [0.24, 0.28], "yaw_rad": 0.0, "dims_mm": {}})
            self.assertEqual(len(ed.fixtures), 1)
            ed.rollback(cp)
            self.assertEqual(len(ed.fixtures), 0)

    def test_paired_regret_quadrants(self):
        self.assertEqual(classify_regret_quadrant(1.0, 1.0)[0], RegretQuadrant.MASTERED)
        q, u = classify_regret_quadrant(1.0, 0.0)
        self.assertEqual(q, RegretQuadrant.HIGH_REGRET_TARGET)
        self.assertEqual(u, 1.0)
        self.assertEqual(classify_regret_quadrant(0.0, 0.0)[0], RegretQuadrant.UNSOLVABLE_OR_TOO_HARD)
        self.assertEqual(classify_regret_quadrant(0.0, 1.0)[0], RegretQuadrant.TEACHER_GAP)

    def test_physical_counterfactual_forks_and_attribution(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            spec = {
                "schema": "scene_factory.v1",
                "seed": 7,
                "scene_name": "test_failed",
                "task_language": "Pick the black bowl and place it on the plate",
                "table": {"offset": [0.0, 0.0, 0.76], "texture_path": "red-wood.png"},
                "physics_dr": {"geom_friction_scale": 0.55, "body_mass_scale": 1.6, "action_delay_ticks": 1},
                "goal": {"relation": "on", "target_id": "akita_black_bowl", "destination_id": "plate"},
                "objects": [
                    {"id": "akita_black_bowl", "world_xy": [0, -0.1]},
                    {"id": "plate", "world_xy": [0, 0.1]},
                    {"id": "red_ramekin", "world_xy": [0.15, 0.0]},
                ],
                "fixtures": [{"id": "kitchen_shelf", "world_xy": [0.24, 0.28]}],
            }
            sp = td / "failed.json"
            sp.write_text(json.dumps(spec), encoding="utf-8")
            forks = create_counterfactual_forks(sp, td / "forks")
            factors = {f["factor"] for f in forks}
            self.assertEqual(factors, {"table_height", "physics_dynamics", "visual_appearance", "clutter", "fixtures_3d"})

            contract = EnvContract(
                scene_id="failed_01", scene_spec_path=str(sp),
                task_language=spec["task_language"], seed=7,
                curriculum_level=4, targeted_hypothesis="test", collection_mode="paired_eval",
            )
            # Simulated student that recovers ONLY when table_height is restored to nominal 0.80m!
            report = run_counterfactual_attribution(
                contract,
                eval_fn=lambda c: 1.0 if "table_height" in c.targeted_hypothesis else 0.0,
                out_dir=td / "cf_eval",
                baseline_sr=0.0,
            )
            self.assertEqual(report.dominant_causal_factor, "table_height")
            self.assertEqual(report.dominant_causal_delta, 1.0)


if __name__ == "__main__":
    unittest.main()
