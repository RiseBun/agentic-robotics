import unittest

from agentic_cap.scene_factory.layout_solver import compile_scene
from agentic_cap.scene_factory.pipeline import OPTIONS, validate


class KitchenTests(unittest.TestCase):
    def test_strict_choices(self):
        graph = {k: v[0] for k, v in OPTIONS.items()}
        validate(graph)
        for bad in ({}, dict(graph, x=1), dict(graph, cup="../model.xml"), dict(graph, relation="near")):
            with self.assertRaises(ValueError):
                validate(bad)

    def test_split_and_determinism(self):
        catalog = {k: dict(radius=0.05, bounds=[[-0.05]*3, [0.05]*3])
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

    def test_expanded_roles(self):
        from agentic_cap.scene_factory.pool import DEST
        catalog = {k: dict(radius=0.04, bounds=[[-0.04]*3,[0.04]*3])
                   for k in [*DEST, "HoneyBottle002", "tomato_sauce"]}
        for name in ("HoneyBottle002", "tomato_sauce"):
            for dest, relation in DEST.items():
                spec = compile_scene(catalog, relation, 2, source=name, dest=dest)
                self.assertEqual(spec["goal"]["target_id"], name)
                self.assertEqual(spec["goal"]["destination_id"], dest)
                self.assertNotIn("black bowl",spec["task_language"])
        with self.assertRaises(ValueError):
            compile_scene(catalog, "inside", 2, source="plate", dest="basket")
        with self.assertRaises(ValueError):
            compile_scene(catalog, "on", 2, source="tomato_sauce", dest="basket")

    def test_legacy_graph(self):
        graph = dict(relation="inside", cup="GlassCup006", honey="HoneyBottle003",
                     extra="second_cup", table="table_light_wood", wall="gray_wall")
        validate(graph)
        self.assertEqual((graph["target"], graph["destination"]), ("akita_black_bowl","basket"))

    def test_unique_layouts_and_unseen_assets(self):
        from agentic_cap.scene_factory.batch import MATRIX
        train = {name for name,_ in MATRIX[:18]}
        self.assertTrue(all(name not in train for name,_ in MATRIX[-3:]))
        self.assertTrue(all(pair in MATRIX[:18] for pair in MATRIX[18:21]))
