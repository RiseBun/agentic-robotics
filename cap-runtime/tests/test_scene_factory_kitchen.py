import unittest
from pathlib import Path

from agentic_cap.scene_factory.asset_catalog import ASSET_SPECS, load_catalog
from agentic_cap.scene_factory.batch import make_batch_graphs
from agentic_cap.scene_factory.layout_solver import compile_scene
from agentic_cap.scene_factory.pipeline import ASSETS, OPTIONS, validate


class KitchenTests(unittest.TestCase):
    def test_strict_choices(self):
        graph = {k: v[0] for k, v in OPTIONS.items()}
        # Ensure relation/destination compatibility for base valid graph
        graph["relation"] = "on"
        graph["destination"] = "plate"
        validate(graph)
        # Legacy 6-key graph without target/destination must still validate cleanly
        legacy = {k: graph[k] for k in ("relation", "cup", "honey", "extra", "table", "wall")}
        norm = validate(legacy)
        self.assertEqual(norm["target"], "akita_black_bowl")
        self.assertEqual(norm["destination"], "plate")
        for bad in (
            {},
            dict(graph, x=1),
            dict(graph, cup="../model.xml"),
            dict(graph, relation="near"),
            dict(graph, relation="on", destination="basket"),
            dict(graph, relation="inside", destination="plate"),
        ):
            with self.assertRaises(ValueError):
                validate(bad)

    def test_split_and_determinism(self):
        catalog = {k: dict(radius=0.05, bounds=[[-0.05] * 3, [0.05] * 3])
                   for k in ("akita_black_bowl", "basket", "plate", "a", "b", "c")}
        for rel in ("on", "inside"):
            for seed in range(1, 21):
                args = (catalog, rel, seed)
                props = ("a", "b", "c")
                a = compile_scene(*args, props=props)
                b = compile_scene(*args, props=props, mirror=True)
                self.assertEqual(a, compile_scene(*args, props=props))
                self.assertLess(a["objects"][0]["world_xy"][1], 0)
                self.assertGreater(b["objects"][0]["world_xy"][1], 0)

    def test_expanded_catalog_and_multi_target_composition(self):
        if not ASSETS.exists():
            self.skipTest("LIBERO assets directory not present")
        cat = load_catalog(ASSETS)
        self.assertEqual(len(cat), len(ASSET_SPECS))
        self.assertGreaterEqual(len(cat), 19)
        s1 = compile_scene(cat, "inside", 3, target="alphabet_soup", destination="basket")
        self.assertEqual(s1["goal"], {"relation": "inside", "target_id": "alphabet_soup", "destination_id": "basket"})
        self.assertIn("alphabet soup can", s1["task_language"])
        s2 = compile_scene(cat, "on", 4, target="porcelain_mug", destination="yellow_plate")
        self.assertEqual(s2["goal"], {"relation": "on", "target_id": "porcelain_mug", "destination_id": "yellow_plate"})
        self.assertIn("white mug", s2["task_language"])
        self.assertIn("yellow plate", s2["task_language"])

    def test_batch_graph_diversity(self):
        train_specs = make_batch_graphs(12, seed_start=1, split="train")
        test_specs = make_batch_graphs(6, seed_start=101, split="test")
        self.assertEqual(len(train_specs), 12)
        self.assertEqual(len({g["target"] for _, g in train_specs}), 12)
        self.assertEqual(len(test_specs), 6)
        for _, g in train_specs + test_specs:
            validate(g)
