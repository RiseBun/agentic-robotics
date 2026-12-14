import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from agentic_cap.scene_factory import eua
from agentic_cap.scene_factory.env_agent import declared_props


class TestEnvironmentAgent(unittest.TestCase):
    def setUp(self):
        self.design = dict(target_id="alphabet_soup", destination_id="plate",
                           extra_libero_props=["red_ramekin"],
                           procedural_assets=[dict(name="green_mug", tool="create_mug",
                                                   color_rgb=[0, 1, 0], dims_mm={"height": 80})])
        self.catalog = {"alphabet_soup": {}, "plate": {}, "red_ramekin": {}}
        self.scene = dict(schema="scene_factory.v1", seed=2, split="train",
                          goal=dict(target_id="can", destination_id="plate"),
                          objects=[dict(id="can", radius=0.03, world_xy=[0, -0.13]),
                                   dict(id="plate", radius=0.07, world_xy=[0, 0.14])])
        self.ep = dict(finalStatus="completed_verified", publicClaimedSuccess=True, offlineSuccess=True)
        self.last = dict(check_success=True, placement=dict(destination_only=True, upright=0.99))

    def test_preserve_procedural_distractor(self):
        self.assertEqual(declared_props(self.design, self.catalog), ["red_ramekin", "green_mug"])
        self.design["target_id"] = "green_mug"
        self.assertEqual(declared_props(self.design, self.catalog), ["red_ramekin"])

    def test_no_overwrites_or_silent_clipping(self):
        for changes in (dict(name="plate"), dict(name="../can"), dict(color_rgb=[1, 0, -1]),
                        dict(dims_mm={"height": float("nan")}), dict(dims_mm={"width": 40}),
                        dict(tool="shell"), dict(material="unknown")):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                design = copy.deepcopy(self.design)
                design["procedural_assets"][0].update(changes)
                declared_props(design, self.catalog)

    def test_never_truncate_explicit_assets(self):
        self.design["procedural_assets"] = [dict(self.design["procedural_assets"][0], name=f"mug{i}")
                                            for i in range(3)]
        with self.assertRaises(ValueError):
            declared_props(self.design, self.catalog)

    def test_matched_edits(self):
        original = copy.deepcopy(self.scene)
        for axis in eua.feasible_axes(self.scene):
            role, idx, *_ = eua.AXES[axis]
            for mm in (-20, 20):
                after = eua.edit(self.scene, axis, mm)
                obj = next(o for o in after["objects"] if o["id"] == self.scene["goal"][role])
                i = after["objects"].index(obj)
                before = original["objects"][i]["world_xy"][idx]
                self.assertAlmostEqual(obj["world_xy"][idx] - before, mm / 1000)
                obj["world_xy"][idx] = before
                self.assertEqual(original, after)
        self.assertEqual(original, self.scene)

    def test_both_directions_must_be_legal(self):
        self.scene["objects"][1]["world_xy"][1] = 0.19
        self.scene["objects"].append(dict(id="prop", radius=0.05, world_xy=[0.12, -0.13]))
        self.assertEqual(eua.feasible_axes(self.scene), ["target_y", "destination_x"])

    def test_non_training_and_unsupported_delay(self):
        for scene in (dict(self.scene, split="test"), dict(self.scene, split=None),
                      dict(self.scene, physics_dr={"action_delay_ticks": 1})):
            with self.assertRaises(ValueError):
                eua.feasible_axes(scene)

    @patch.object(eua.requests, "post")
    def test_rule_no_network_and_model_cannot_write_code(self, post):
        choices = ["target_x", "destination_x"]
        feedback = dict(phase="released_off_target_or_dropped")
        self.assertEqual(eua.choose_axis(feedback, choices, 2, "rule")["axis"], "destination_x")
        post.assert_not_called()
        for request in (dict(axis="target_x", hypothesis="ok", python="1+2"),
                        dict(axis="destination_y", hypothesis="out of bounds")):
            post.return_value.json.return_value = {"choices": [{"message": {"content": json.dumps(request)}}]}
            with self.assertRaises(ValueError):
                eua.choose_axis(feedback, choices, 2, "qwen")

    def test_feedback_allowlist(self):
        feedback = eua.feedback_for(dict(label="teacher_only", teacher_status="completed_verified",
                                         student=False, steps=560, phase="x", stalled_steps=40,
                                         trajectory="private", placement={"upright": 1.0}))
        self.assertEqual(set(feedback), {"label", "teacher_status", "student", "steps", "phase", "stalled_steps"})

    def test_pair_outcomes(self):
        for success in (True, False):
            student = dict(success=success)
            self.assertEqual(eua.classify(self.ep, self.last, student),
                             "both_solved" if success else "teacher_only")
            failure = dict(finalStatus="budget_exhausted", publicClaimedSuccess=False, offlineSuccess=False)
            self.assertEqual(eua.classify(failure, dict(check_success=False), student),
                             "student_only" if success else "both_failed")

    def test_conflicting_evidence(self):
        student = dict(success=False)
        for last in (dict(check_success=False), dict(check_success=True, placement=dict(
                destination_only=False, upright=1.0))):
            self.assertEqual(eua.classify(self.ep, last, student), "disagreement")
        with self.assertRaises(ValueError):
            eua.classify(dict(self.ep, finalStatus="llm_error"), self.last, student)
        with self.assertRaises(ValueError):
            eua.classify(self.ep, self.last, dict(success=None))

    def test_trajectory_quality(self):
        f = {"actions": np.ones((8, 8))}
        self.assertEqual(eua.quality_issue(f, [], f["actions"][:, 7] < 0.5), "gripper_cycle")
        f["actions"][2:5, 7] = 0
        self.assertEqual(eua.quality_issue(f, [{"execution": "failed"}], f["actions"][:, 7] < 0.5), "retry")
        for key in ("obs/agentview_rgb", "obs/wrist_rgb"):
            f[key] = np.arange(8 * 12).reshape(8, 2, 2, 3)
        self.assertIsNone(eua.quality_issue(f, [], f["actions"][:, 7] < 0.5))
        f["obs/wrist_rgb"][-1] = f["obs/wrist_rgb"][0]
        self.assertEqual(eua.quality_issue(f, [], f["actions"][:, 7] < 0.5), "camera")

    def test_candidate_queue_excludes_unverified_and_retries(self):
        rows = [dict(label=label, quality_issue=None) for label in
                ("error", "both_failed", "both_solved", "teacher_only", "disagreement")]
        rows.extend([dict(label="teacher_only"), dict(label="teacher_only", quality_issue="retry")])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            eua.write_report(root, dict(seed=2, ckpt_sha256="abc", results=rows))
            self.assertEqual(eua.read(root / "curriculum.json")["review_candidates"], [rows[3]])

    @patch.object(eua, "run_logged")
    def test_changed_scene_never_sent_to_student(self, run):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            spec = root / "scene_spec.json"
            eua.save(spec, self.scene)
            ckpt = root / "student.pt"
            ckpt.write_bytes(b"fake")
            run.side_effect = lambda *args: spec.write_text("{}")
            with self.assertRaisesRegex(ValueError, "scene changed"):
                eua.evaluate(root, ckpt, eua.digest(ckpt))
            self.assertEqual(run.call_count, 1)

    def test_existing_run_protected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            eua.save(root / "scene_spec.json", self.scene)
            (root / "teacher").mkdir()
            with self.assertRaises(FileExistsError):
                eua.evaluate(root, root / "student.pt", "abc")

    @patch.object(eua, "choose_axis")
    def test_no_edit_on_untrusted_feedback(self, propose):
        for label in ("error", "disagreement"):
            with self.assertRaises(ValueError):
                eua.run_pair(None, None, dict(results=[dict(label=label)]), "qwen")
        propose.assert_not_called()

    def test_no_one_sided_pair(self):
        self.scene["objects"][0]["world_xy"] = [0.088, -0.088]
        self.scene["objects"][1]["world_xy"] = [0.088, 0.191]
        self.assertEqual(eua.feasible_axes(self.scene), [])
        with self.assertRaisesRegex(ValueError, "no feasible"):
            eua.choose_axis({}, [], 5, "qwen")
