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
