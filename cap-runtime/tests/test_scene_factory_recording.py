import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from agentic_cap.scene_factory.dataset import trial_report
from agentic_cap.scene_factory.recording import validate_raw


class RecordingTest(unittest.TestCase):
    def setUp(self):
        self.data = {"ticks": np.arange(32), "obs/tcp_xyz": np.zeros((32, 3)),
                     "actions": np.zeros((32, 8)), "delta_eef_xyz": np.zeros((32, 3))}

    def test_delta_is_compared_only_across_contiguous_ticks(self):
        self.data["ticks"][15:] += 20
        self.data["obs/tcp_xyz"][15:] += .1
        self.assertEqual(validate_raw(self.data), 32)
        self.data["delta_eef_xyz"][15, 0] = .01
        with self.assertRaises(AssertionError):
            validate_raw(self.data)

    def test_reject_duplicate_or_all_disconnected_ticks(self):
        for ticks in (np.zeros(32), np.arange(32)*2):
            with self.assertRaises(ValueError):
                validate_raw(dict(self.data, ticks=ticks))

    def test_reject_invalid_channels(self):
        for arr in [np.zeros((32, 7)), np.full((32, 8), np.nan)]:
            with self.assertRaises(ValueError):
                validate_raw(dict(self.data, actions=arr))

    def test_rerun_uses_own_verdict_and_requires_identical_scene(self):
        with tempfile.TemporaryDirectory() as tmp:
            scene = Path(tmp)
            folder = scene/"r3/s00"
            arm = folder/"arm_verified_v3"
            arm.mkdir(parents=True)
            spec = {"seed": 1}
            (scene/"scene_spec.json").write_text(json.dumps(spec))
            sha = hashlib.sha256((scene/"scene_spec.json").read_bytes()).hexdigest()
            (folder/"source.json").write_text(json.dumps(dict(seed=1, trial="r3", sha256=sha)))
            ep = dict(seed=1, trial="r3", suite="scene_factory", episodeId="new",
                      finalStatus="budget_exhausted", publicClaimedSuccess=False,
                      offlineSuccess=False, mode="verified_v3")
            (arm/"ep_t0_s1.json").write_text(json.dumps(ep))
            old = dict(settled=True, preflight={"can": {}}, public=True, offline=True, episode="old")
            report, _ = trial_report(scene, folder, spec, old)
            self.assertFalse(report["public"] or report["offline"])
            self.assertEqual(report["episode"], "new")
            (scene/"scene_spec.json").write_text("{}")
            with self.assertRaises(ValueError):
                trial_report(scene, folder, spec, old)
