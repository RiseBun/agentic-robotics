import importlib.util
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

try:
    import h5py
    from agentic_cap.scene_factory.asset_catalog import CANONICAL_QUAT_WXYZ, load_catalog
    from agentic_cap.scene_factory.domain_randomization import (
        HOLDOUT_TABLE_TEXTURES,
        HOLDOUT_WALL_TEXTURES,
        TRAIN_TABLE_TEXTURES,
        TRAIN_WALL_TEXTURES,
        apply_dr_to_scene,
        sample_dr_config,
    )
    from agentic_cap.scene_factory.layout_solver import compile_scene
    from agentic_cap.scene_factory.mimic_generator import compute_7dof_delta_eef
    from agentic_cap.scene_factory.pipeline import ASSETS
except ImportError as _exc:
    raise unittest.SkipTest(f"Optional sim/h5py dependency not installed in protocol CI: {_exc}")


class Sim2RealDataFactoryTests(unittest.TestCase):
    def test_hope_assets_upright_canonical_bounds(self):
        if not ASSETS.exists():
            self.skipTest("LIBERO assets directory not present")
        cat = load_catalog(ASSETS)
        for name in CANONICAL_QUAT_WXYZ:
            entry = cat[name]
            lo, hi = entry["bounds"]
            dims = [hi[i] - lo[i] for i in range(3)]
            # Upright cans/bottles/cartons must have height (Z) strictly larger than X and Y
            self.assertGreater(dims[2], dims[0], f"{name} should be upright along Z: {dims}")
            self.assertGreater(dims[2], dims[1], f"{name} should be upright along Z: {dims}")
            self.assertAlmostEqual(entry["canonical_up_local"][1], 1.0, places=5)

    def test_five_axis_dr_determinism_and_disjoint_splits(self):
        self.assertEqual(set(TRAIN_TABLE_TEXTURES) & set(HOLDOUT_TABLE_TEXTURES), set())
        self.assertEqual(set(TRAIN_WALL_TEXTURES) & set(HOLDOUT_WALL_TEXTURES), set())

        dr_a = sample_dr_config(seed=7, split="train", enable_dr=True)
        dr_b = sample_dr_config(seed=7, split="train", enable_dr=True)
        self.assertEqual(dr_a, dr_b)

        for s in range(1, 15):
            tr = sample_dr_config(seed=s, split="train", enable_dr=True)
            te = sample_dr_config(seed=s, split="test", enable_dr=True)
            self.assertIn(Path(tr["table"]["texture_path"]).name, TRAIN_TABLE_TEXTURES)
            self.assertIn(Path(te["table"]["texture_path"]).name, HOLDOUT_TABLE_TEXTURES)
            self.assertIn(Path(tr["appearance"]["wall"]).name, TRAIN_WALL_TEXTURES)
            self.assertIn(Path(te["appearance"]["wall"]).name, HOLDOUT_WALL_TEXTURES)
            self.assertTrue(0.77 <= tr["table"]["offset"][2] <= 0.83)
            self.assertTrue(te["table"]["offset"][2] < 0.77 or te["table"]["offset"][2] > 0.83)

        no_dr = sample_dr_config(seed=7, split="train", enable_dr=False)
        self.assertFalse(no_dr["enabled"])
        self.assertEqual(no_dr["physics_dr"]["geom_friction_scale"], 1.0)
        self.assertEqual(no_dr["physics_dr"]["body_mass_scale"], 1.0)

    def test_7dof_delta_eef_math(self):
        n = 5
        xyz = np.array([[0.1 * t, 0.0, 0.8] for t in range(n)], dtype=np.float32)
        quats = []
        for t in range(n):
            q_xyzw = Rotation.from_euler("z", 0.2 * t).as_quat()
            quats.append([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]])
        wxyz = np.asarray(quats, dtype=np.float32)
        grip = np.array([1.0, 1.0, 0.0, 0.0, 1.0], dtype=np.float32)
        d7 = compute_7dof_delta_eef(xyz, wxyz, grip)
        self.assertEqual(d7.shape, (n, 7))
        np.testing.assert_allclose(d7[:4, 0], 0.1, atol=1e-5)
        np.testing.assert_allclose(d7[:4, 5], 0.2, atol=1e-5)
        np.testing.assert_allclose(d7[:, 6], grip, atol=1e-6)

    def test_lerobot_v2_exporter_and_validator(self):
        repo_root = Path(__file__).resolve().parents[2]
        exp_path = repo_root / "scripts/linux/export-lerobot-v2.py"
        spec = importlib.util.spec_from_file_location("export_lerobot_v2", exp_path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            h5p = td / "mini.h5"
            n = 32
            with h5py.File(h5p, "w") as hf:
                g = hf.create_group("data/demo_0")
                obs = g.create_group("obs")
                obs.create_dataset("agentview_rgb", data=np.full((n, 64, 64, 3), 120, dtype=np.uint8))
                obs.create_dataset("wrist_rgb", data=np.full((n, 64, 64, 3), 80, dtype=np.uint8))
                obs.create_dataset("qpos", data=np.zeros((n, 7), dtype=np.float32))
                obs.create_dataset("gripper_pos", data=np.ones((n, 1), dtype=np.float32))
                obs.create_dataset("tcp_xyz", data=np.zeros((n, 3), dtype=np.float32))
                wxyz = np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (n, 1))
                obs.create_dataset("tcp_wxyz", data=wxyz)
                g.create_dataset("actions", data=np.zeros((n, 8), dtype=np.float32))
                g.create_dataset("delta_eef_xyz", data=np.zeros((n, 3), dtype=np.float32))
                g.create_dataset("action_delta_eef", data=np.zeros((n, 7), dtype=np.float32))
                g.attrs["task_language"] = "Pick the black bowl and place it on the plate"
                g.attrs["target"] = "akita_black_bowl"
                g.attrs["destination"] = "plate"
                g.attrs["has_recovery"] = True
                g.attrs["dr_enabled"] = True

            out_ds = td / "lerobot_ds"
            info = mod.export_h5_to_lerobot_v2(h5p, out_ds, fps=20)
            self.assertEqual(info["total_episodes"], 1)
            self.assertEqual(info["total_frames"], n)
            val = mod.validate_lerobot_v2(out_ds)
            self.assertTrue(val["valid"])
            self.assertEqual(val["total_frames"], n)

            # Exercise the exact invocation used by run-autonomous-data-factory-eval.
            import json
            import subprocess
            import sys
            cli_out = td / "factory"
            proc = subprocess.run(
                [sys.executable, str(exp_path), "--h5", str(h5p), "--out", str(cli_out),
                 "--repo-id", "local/eua2_autonomous_factory"],
                check=True, capture_output=True, text=True,
            )
            self.assertEqual(json.loads((cli_out / "meta/info.json").read_text())["repo_id"],
                             "local/eua2_autonomous_factory")
            self.assertIn('"valid": true', proc.stdout)



    def test_procedural_assets_and_hybrid_engine(self):
        from agentic_cap.scene_factory.hybrid_catalog import HybridAssetEngine
        from agentic_cap.scene_factory.procedural_assets import (
            create_bowl, create_box, create_cylinder_can, create_mug, create_tray,
        )
        from agentic_cap.scene_factory.domain_randomization import sample_progressive_dr

        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            eng = HybridAssetEngine(ASSETS, td / "hybrid")
            mug = create_mug(td / "proc", name="t_mug", diameter=0.085, height=0.095, material="ceramic")
            bowl = create_bowl(td / "proc", name="t_bowl", diameter=0.105, height=0.048, material="ceramic")
            box = create_box(td / "proc", name="t_box", width=0.06, depth=0.045, height=0.05, material="cardboard")
            tray = create_tray(td / "proc", name="t_tray", width=0.18, depth=0.15, rim_height=0.022, material="wood")
            can = create_cylinder_can(td / "proc", name="t_can", diameter=0.056, height=0.088, material="metal")

            for sp in (mug, bowl, box, tray, can):
                self.assertTrue(Path(sp.xml_path).exists())
                self.assertGreater(sp.dynamics["estimated_mass_kg"], 0.01)
                self.assertTrue(Path(sp.material["texture"]).exists())
                eng.register(sp)

            self.assertEqual(eng.summary()["procedural"], 5)
            # Compile a hybrid scene mixing procedural target + procedural tray + LIBERO distractor
            sc = compile_scene(eng.catalog, "on", 11, target="t_can", destination="t_tray", props=["t_mug"])
            self.assertEqual(sc["goal"]["target_id"], "t_can")
            self.assertEqual(sc["goal"]["destination_id"], "t_tray")

            # Progressive DR L0..L5 monotonicity checks
            l0 = sample_progressive_dr(11, level=0)
            l2 = sample_progressive_dr(11, level=2)
            l3 = sample_progressive_dr(11, level=3)
            l4 = sample_progressive_dr(11, level=4)
            self.assertFalse(l0["enabled"])
            self.assertEqual(l2["physics_dr"]["geom_friction_scale"], 1.0)
            self.assertFalse(l2["geometry_dr"]["enabled"])
            self.assertTrue(l3["geometry_dr"]["enabled"])
            self.assertGreater(l4["recovery_prob"], l3["recovery_prob"])
if __name__ == "__main__":
    unittest.main()
