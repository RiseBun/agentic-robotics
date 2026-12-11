"""Unit tests for LiberoBackend, LiberoEpisode, LiberoSystem, and 3-valued public verification."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from agentic_cap.libero_backend import (
    LiberoBackend,
    LiberoEpisode,
    LiberoSystem,
    libero_system_description,
    validate_libero_goal,
)
from agentic_cap.robot_primitives import default_libero_panda_profile, enabled_primitives


class LiberoUnitTest(unittest.TestCase):
    def test_profile_and_capability_gating(self):
        profile = default_libero_panda_profile()
        self.assertEqual(profile['robot_id'], 'panda_libero')
        self.assertEqual(profile['arms'], ['primary'])
        self.assertEqual(profile['force_sensing'], 'none')
        prims = enabled_primitives(profile)
        self.assertEqual(
            set(prims),
            {'localize_3d', 'propose_contact', 'look_at', 'move_free', 'move_compliant',
             'rotate_tool', 'control_ee', 'retract_safe', 'verify_state'},
        )
        self.assertIn('place', prims['propose_contact']['modes'])
        desc = libero_system_description(profile)
        self.assertEqual(desc['embodiment'], 'libero')
        self.assertIn('hold_stop', desc['out_of_band_primitives'])
        self.assertIn('move_sync', desc['disabled_primitives'])

    def test_goal_validation(self):
        g = validate_libero_goal({'all': [{'predicate': 'on', 'object': 'black bowl', 'support': 'plate'}, {'predicate': 'empty_gripper'}]})
        self.assertEqual(len(g['all']), 2)
        with self.assertRaises(ValueError):
            validate_libero_goal({'all': [{'predicate': 'on', 'object': 'plate', 'support': 'plate'}]})
        with self.assertRaises(ValueError):
            validate_libero_goal({'all': [{'predicate': 'teleport', 'object': 'bowl'}]})

    def test_libero_system_plan_validation_and_binding(self):
        sys = LiberoSystem('ep123')
        accepted = sys.set_plan({
            'nodes': [
                {'id': 'n1', 'skill': {'name': 'localize_3d', 'arguments': {'query': 'black bowl'}}, 'depends_on': []},
                {'id': 'n2', 'skill': {'name': 'propose_contact', 'arguments': {'target': 'black bowl#0', 'mode': 'grasp'}}, 'depends_on': ['n1']},
                {'id': 'n3', 'skill': {'name': 'propose_contact', 'arguments': {'target': 'plate', 'mode': 'place'}}, 'depends_on': ['n2']},
            ]
        })
        self.assertEqual(len(accepted['nodes']), 3)
        # Bimanual primitive must be rejected by capability gate
        with self.assertRaises(ValueError):
            sys.set_plan({'nodes': [{'id': 'bad', 'skill': {'name': 'move_sync', 'arguments': {'targets': {}}}, 'depends_on': []}]})

    def test_three_valued_verifier_verified_failed_unknown_without_simulator_truth(self):
        class DummyEp:
            id = 'ep_test'
            gripper = 1.0
            directory = Path(tempfile.mkdtemp())

        ep = DummyEp()
        backend = LiberoBackend(ep, evaluation=False)
        # Note: adapter is None -> proves verify() never touches adapter.check_success()!
        backend.baselines['black bowl#1'] = [0.59, 0.20, 0.02]
        backend.objects['plate'] = {
            'position_xyz': [0.71, 0.20, 0.00],
            'bbox_min_xyz': [0.65, 0.14, -0.003],
            'bbox_max_xyz': [0.77, 0.26, 0.008],
            'extent_xyz': [0.12, 0.12, 0.011],
        }

        goal = {'all': [{'predicate': 'on', 'object': 'black bowl#1', 'support': 'plate'}, {'predicate': 'empty_gripper'}]}

        # Case 1: Gripper still closed -> on() must return 'unknown' (release evidence required), empty_gripper 'failed'
        snap_closed = {'gripper_normalized': 0.05, 'last_gripper_command': 'closed', 'tcp_xyz': [0.71, 0.20, 0.06]}
        v1 = backend.verify(goal, snap_closed)
        self.assertEqual(v1['conditions'][0]['status'], 'unknown')
        self.assertEqual(v1['conditions'][0]['reason'], 'placement_requires_release_evidence')
        self.assertEqual(v1['conditions'][1]['status'], 'failed')

        # Case 2: Gripper open, bowl actually resting on plate -> 'verified'
        snap_open = {'gripper_normalized': 0.95, 'last_gripper_command': 'open', 'tcp_xyz': [0.71, 0.20, 0.18]}
        bowl_on_plate = [{'position_xyz': [0.715, 0.205, 0.025], 'bbox_min_xyz': [0.665, 0.155, 0.005], 'bbox_max_xyz': [0.765, 0.255, 0.045]}]
        plate_det = [{'position_xyz': [0.71, 0.20, 0.00], 'bbox_min_xyz': [0.65, 0.14, -0.003], 'bbox_max_xyz': [0.77, 0.26, 0.008]}]
        with mock.patch.object(backend, '_segment_instances', side_effect=[('agentview', None, bowl_on_plate), ('agentview', None, plate_det)]):
            v2 = backend.verify(goal, snap_open)
        self.assertEqual(v2['status'], 'verified')

        # Case 3: Gripper open, bowl fell BESIDE the plate -> 'failed'
        bowl_missed = [{'position_xyz': [0.59, 0.20, 0.02], 'bbox_min_xyz': [0.54, 0.15, 0.0], 'bbox_max_xyz': [0.64, 0.25, 0.04]}]
        with mock.patch.object(backend, '_segment_instances', side_effect=[('agentview', None, bowl_missed), ('agentview', None, plate_det)]):
            v3 = backend.verify(goal, snap_open)
        self.assertEqual(v3['status'], 'failed')
        self.assertEqual(v3['conditions'][0]['reason'], 'object_not_on_support')

        # Case 4: Occluded (SAM3 returns no bowl) -> 'unknown'
        with mock.patch.object(backend, '_segment_instances', side_effect=[('agentview', None, []), ('agentview', None, plate_det)]):
            v4 = backend.verify(goal, snap_open)
        self.assertEqual(v4['status'], 'unknown')
        self.assertEqual(v4['conditions'][0]['reason'], 'fresh_segmentation_unavailable')

    def test_low_confidence_sam3_returns_empty_and_admit_has_postconditions(self):
        import time
        from agentic_cap.robot_system import TaskExecutive
        sys = LiberoSystem('ep456')
        sys.set_plan({'nodes': [{'id': 'loc', 'skill': {'name': 'localize_3d', 'arguments': {'query': 'black bowl'}}, 'depends_on': []}]})
        snap = {'captured_at': time.time(), 'control_step': 1, 'evidence_ref': 'frame-000001.png',
                'gripper_normalized': 0.95, 'last_gripper_command': 'open', 'localized_objects': {}}
        published = sys.publish(snap, {'all': [{'predicate': 'empty_gripper'}]}, 1, lambda g, s: {},
                                status='ready', active=None, segments={})
        node = published['task']['nodes'][0]
        binding = TaskExecutive.admit(published, node)
        self.assertEqual(binding['postconditions'], [])

        class FakeSeg:
            score = 0.0002
            mask = np.ones((24, 24), dtype=bool)
        class FakeRes:
            ok = True
            segmentations = [FakeSeg()]
        class DummyEp:
            id = 'ep_low'
            gripper = 1.0
            directory = Path(tempfile.mkdtemp())
        backend = LiberoBackend(DummyEp(), evaluation=False)
        with mock.patch.object(backend, '_get_camera', return_value=('agentview', mock.MagicMock())), \
             mock.patch('cap_harness.providers.sam3.client.Sam3Provider.segment_text', return_value=FakeRes()):
            _, _, insts = backend._segment_instances('ramekin', 'overview')
        self.assertEqual(insts, [])
        self.assertAlmostEqual(backend._last_sam3_top_score, 0.0002, places=4)


if __name__ == '__main__':
    unittest.main()
