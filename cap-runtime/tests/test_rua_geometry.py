"""RUA experiments use public observations only, including in tests."""
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from agentic_cap import rua_geometry as geometry
from agentic_cap.libero_backend import LiberoBackend


def box(center, size):
    half = np.asarray(size) / 2
    return dict(position_xyz=center, bbox_min_xyz=(center - half).tolist(),
                bbox_max_xyz=(center + half).tolist(), extent_xyz=size)


def rectangle(width, length, yaw):
    x, y = np.meshgrid(np.linspace(-length/2, length/2, 50), np.linspace(-width/2, width/2, 25))
    c, s = np.cos(yaw), np.sin(yaw)
    return np.stack([.65 + c*x - s*y, -.1 + s*x + c*y, .01 + x*0], axis=-1).reshape(-1, 3)


class RuaGeometryTest(unittest.TestCase):
    def backend(self, level):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        episode = SimpleNamespace(id='fake', directory=Path(temp.name), gripper=1.)
        with patch.dict(os.environ, RUA_TRIAL=level):
            return LiberoBackend(episode, evaluation=False)

    def test_rotation_and_outlier_rejection(self):
        for yaw in [-1.2, .45, 0.]:
            xyz = np.vstack([rectangle(.04, .105, yaw), [[.5, .6, .7]]])
            q = geometry.footprint(xyz)
            np.testing.assert_allclose(q, [0., np.cos(yaw/2), np.sin(yaw/2), 0.], atol=1e-6)

    def test_decline_square_wide_and_sparse(self):
        self.assertIsNone(geometry.footprint(rectangle(.06, .06, .4)))
        self.assertIsNone(geometry.footprint(rectangle(.09, .16, .4)))
        self.assertIsNone(geometry.footprint(rectangle(.04, .1, .4)[:20]))

    def test_base_preserved_and_new_depth_inside_flat_box(self):
        item = box([.65, -.1, -.001], [.09, .08, .017])
        item["axis_quat"] = geometry.footprint(rectangle(.04, .105, .72))
        base = self.backend("")._build_grasp_candidates("box", item, max_candidates=4)
        self.assertIn("rim", base[0]["candidate_key"])
        for level in ["r1", "r2", "r3"]:
            cand = self.backend(level)._build_grasp_candidates("box", item, max_candidates=4)[0]
            self.assertEqual(cand["candidate_key"], "box:oriented_narrow")
            self.assertGreater(cand["contact_xyz"][2], item["bbox_min_xyz"][2])
            self.assertLess(cand["contact_xyz"][2], item["bbox_max_xyz"][2])

    def test_retire_only_same_contact_until_it_moves(self):
        xyz = np.array([.55, .01, .08])
        failed = [("can:x", xyz)]
        near, far, other = [
            dict(candidate_key=k, contact_xyz=(xyz + [d, 0, 0]).tolist())
            for k, d in [("can:x", .011), ("can:x", .014), ("can:y", .0)]
        ]
        self.assertEqual(geometry.distinct([near, far, other], failed), [far, other])

    def holding(self, level, width, seen):
        backend = self.backend(level)
        backend.objects["cup"] = box([.6, .1, .04], [.08, .08, .07])
        snap = dict(gripper_normalized=width, last_gripper_command="closed", tcp_xyz=[.62, .1, .18])
        with patch.object(backend, "_segment_instances", return_value=("overview", None, seen)):
            return backend.verify({"all": [dict(predicate="holding", object="cup")]}, snap)["status"]

    def test_occlusion_or_nearly_closed_alone_cannot_verify(self):
        self.assertEqual(self.holding("base", .012, []), "verified")
        for width in [None, .012, .043]:
            self.assertEqual(self.holding("r2", width, []), "unknown")
        lifted = [dict(position_xyz=[.62, .1, .17])]
        self.assertEqual(self.holding("r3", .012, lifted), "unknown")
        self.assertEqual(self.holding("r3", .044, lifted), "verified")

    def test_still_at_origin_or_remote_detection(self):
        self.assertEqual(self.holding("r3", .043, [dict(position_xyz=[.6, .1, .04])]), "failed")
        self.assertEqual(self.holding("r3", .043, [dict(position_xyz=[.42, .1, .17])]), "unknown")
        self.assertEqual(self.holding("r3", .49, []), "verified")

    def placement(self, obj, dest, wrist, predicate="inside"):
        backend = self.backend("r2")
        snap = dict(gripper_normalized=.95, last_gripper_command="open", tcp_xyz=[.6, .1, .27])
        cond = dict(predicate=predicate, object="cup")
        cond["container" if predicate == "inside" else "support"] = "basket"
        def detect(query, camera):
            result = wrist if camera == "wrist" else (obj if query == "cup" else [dest])
            return camera, None, result
        with patch.object(backend, "_segment_instances", side_effect=detect):
            return backend.verify(dict(all=[cond]), snap)["status"]

    def test_wrist_can_resolve_hidden_item(self):
        basket = box([.6, .1, .05], [.2, .2, .1])
        cup = box([.61, .1, .05], [.06, .06, .07])
        self.assertEqual(self.placement([], basket, []), "unknown")
        self.assertEqual(self.placement([], basket, [cup]), "verified")

    def test_support_itself_or_above_rim_cannot_certify_inside(self):
        basket = box([.6, .1, .05], [.2, .2, .1])
        self.assertNotEqual(self.placement([basket], basket, [basket]), "verified")
        too_high = box([.6, .1, .17], [.06, .06, .06])
        self.assertNotEqual(self.placement([too_high], basket, []), "verified")
        self.assertNotEqual(self.placement([basket], basket, [], "on"), "verified")
