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
    _render_crop_sheet,
    libero_system_description,
    validate_libero_goal,
    validate_libero_skill_call,
)
from agentic_cap.robot_primitives import default_libero_panda_profile, enabled_primitives
from agentic_cap.spatial_relations import compute_spatial_relations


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

    def test_spatial_relation_graph_disambiguates_cabinet_drawer_and_between(self):
        # Task 4 cabinet scenario: bowl#0 on top of cabinet, bowl#1 inside open top drawer
        cabinet_objs = {
            'wooden cabinet': {'bbox_min_xyz': [0.68, -0.25, 0.0], 'bbox_max_xyz': [0.92, 0.01, 0.217]},
            'wooden cabinet#0': {'bbox_min_xyz': [0.68, -0.25, 0.0], 'bbox_max_xyz': [0.92, 0.01, 0.217]},
            'black bowl': {'bbox_min_xyz': [0.75, -0.17, 0.22], 'bbox_max_xyz': [0.85, -0.07, 0.27]},
            'black bowl#0': {'bbox_min_xyz': [0.75, -0.17, 0.22], 'bbox_max_xyz': [0.85, -0.07, 0.27]},
            'black bowl#1': {'bbox_min_xyz': [0.69, -0.18, 0.16], 'bbox_max_xyz': [0.79, -0.08, 0.204]},
        }
        g_cab = compute_spatial_relations(cabinet_objs)
        self.assertNotIn('black bowl', g_cab['per_object'])  # deduplicated alias
        self.assertTrue(any('black bowl#0 on_top_of wooden cabinet#0' in r for r in g_cab['relations']))
        self.assertTrue(any('black bowl#1 inside_compartment_of wooden cabinet#0' in r for r in g_cab['relations']))

        # Task 0 between scenario: bowl#0 lies cleanly between plate#0 and white cup#0
        between_objs = {
            'plate#0': {'bbox_min_xyz': [0.65, 0.14, 0.0], 'bbox_max_xyz': [0.77, 0.26, 0.01]},
            'white cup#0': {'bbox_min_xyz': [0.43, 0.16, 0.0], 'bbox_max_xyz': [0.51, 0.24, 0.05]},
            'black bowl#0': {'bbox_min_xyz': [0.54, 0.15, 0.0], 'bbox_max_xyz': [0.64, 0.25, 0.04]},
            'black bowl#1': {'bbox_min_xyz': [0.54, -0.20, 0.0], 'bbox_max_xyz': [0.64, -0.10, 0.04]},
        }
        g_btw = compute_spatial_relations(between_objs)
        self.assertTrue(any('black bowl#0 between' in r for r in g_btw['between_relations']))
        self.assertFalse(any('black bowl#1 between' in r for r in g_btw['between_relations']))

    def test_transactional_skill_validation_and_plan_admission(self):
        profile = default_libero_panda_profile()
        n1, a1 = validate_libero_skill_call(profile, 'execute_grasp_transaction', {'arm': 'primary', 'target': 'black bowl#1', 'max_retries': 3})
        self.assertEqual(n1, 'execute_grasp_transaction')
        self.assertEqual(a1['max_retries'], 3)
        n2, a2 = validate_libero_skill_call(profile, 'execute_place_transaction', {'arm': 'primary', 'target': 'plate', 'held_object': 'black bowl#1', 'clearance_m': 0.055})
        self.assertEqual(n2, 'execute_place_transaction')
        self.assertAlmostEqual(a2['clearance_m'], 0.055)
        with self.assertRaises(ValueError):
            validate_libero_skill_call(profile, 'execute_grasp_transaction', {'arm': 'primary', 'target': 'bowl', 'max_retries': 9})
        with self.assertRaises(ValueError):
            validate_libero_skill_call(profile, 'execute_place_transaction', {'arm': 'primary', 'target': 'plate', 'clearance_m': 0.50})

        sys = LiberoSystem('ep_v3')
        accepted = sys.set_plan({
            'nodes': [
                {'id': 'g1', 'skill': {'name': 'execute_grasp_transaction', 'arguments': {'arm': 'primary', 'target': 'black bowl#1'}}, 'depends_on': []},
                {'id': 'p1', 'skill': {'name': 'execute_place_transaction', 'arguments': {'arm': 'primary', 'target': 'plate', 'held_object': 'black bowl#1'}}, 'depends_on': ['g1']},
            ]
        })
        self.assertEqual(len(accepted['nodes']), 2)

    def test_far_side_rim_preference_and_place_orientation_preservation(self):
        class DummyEp:
            id = 'ep_geom'
            gripper = 1.0
            directory = Path(tempfile.mkdtemp())

        backend = LiberoBackend(DummyEp(), evaluation=False)
        drawer_bowl = {
            'position_xyz': [0.74, -0.13, 0.18],
            'bbox_min_xyz': [0.69, -0.18, 0.16],
            'bbox_max_xyz': [0.79, -0.08, 0.204],
            'extent_xyz': [0.10, 0.10, 0.044],
        }
        cands = backend._build_grasp_candidates('black bowl#1', drawer_bowl, max_candidates=4)
        self.assertEqual(cands[0]['candidate_key'], 'black bowl#1:rim_minus_x')

        # Simulate holding with rim_minus_x orientation & offset
        backend.held_hint = 'black bowl#1'
        backend.active_grasp_offset_xy = [-0.04, 0.0]
        backend.active_grasp_quat_wxyz = [0.0, 0.707107, 0.707107, 0.0]
        plate = {
            'position_xyz': [0.70, 0.20, 0.004],
            'bbox_min_xyz': [0.64, 0.14, -0.002],
            'bbox_max_xyz': [0.76, 0.26, 0.010],
            'extent_xyz': [0.12, 0.12, 0.012],
        }
        pcands = backend._build_place_candidates('plate', plate, clearance_m=0.055)
        self.assertEqual(len(pcands), 2)
        self.assertEqual(pcands[0]['quat_wxyz'], [0.0, 0.707107, 0.707107, 0.0])
        self.assertAlmostEqual(pcands[0]['contact_xyz'][0], 0.66, places=3)
        self.assertAlmostEqual(pcands[0]['contact_xyz'][1], 0.20, places=3)
        # Fallback candidate rotated to default yaw must rotate (-0.04, 0) -> (0, +0.04) or (0, -0.04) keeping radius 0.04m
        self.assertAlmostEqual(
            float(np.linalg.norm(np.array(pcands[1]['applied_grasp_offset_xy']))),
            0.04,
            places=3,
        )

        # Narrow tall bottle/can (extent <= 0.072m) must generate centroid grasps cleanly at ~35% below top
        bottle = {
            'position_xyz': [0.55, -0.10, 0.07],
            'bbox_min_xyz': [0.525, -0.125, 0.0],
            'bbox_max_xyz': [0.575, -0.075, 0.14],
            'extent_xyz': [0.05, 0.05, 0.14],
        }
        bcands = backend._build_grasp_candidates('red bottle#0', bottle, max_candidates=4)
        self.assertEqual(len(bcands), 2)
        self.assertEqual(bcands[0]['candidate_key'], 'red bottle#0:centroid_y')
        self.assertAlmostEqual(bcands[0]['contact_xyz'][2], 0.095, places=3)

    def test_overlapping_cross_query_detection_warns_instead_of_next_to(self):
        # Cross-query duplicate detection (e.g. 'gray bowl' re-segmenting 'black bowl') must warn same_or_overlapping_with
        dup_objs = {
            'black bowl#0': {'bbox_min_xyz': [0.66, -0.01, 0.01], 'bbox_max_xyz': [0.76, 0.09, 0.06]},
            'gray bowl#0': {'bbox_min_xyz': [0.661, -0.009, 0.01], 'bbox_max_xyz': [0.759, 0.091, 0.06]},
        }
        g = compute_spatial_relations(dup_objs)
        self.assertTrue(any('same_or_overlapping_with' in r for r in g['relations']))
        self.assertFalse(any('next_to' in r for r in g['relations']))

    def test_inside_predicate_and_place_relation_validation(self):
        profile = default_libero_panda_profile()
        n, a = validate_libero_skill_call(
            profile,
            'execute_place_transaction',
            {'arm': 'primary', 'target': 'basket#0', 'held_object': 'red bottle#0', 'relation': 'inside'},
        )
        self.assertEqual(n, 'execute_place_transaction')
        self.assertEqual(a['relation'], 'inside')
        with self.assertRaises(ValueError):
            validate_libero_skill_call(profile, 'execute_place_transaction', {'arm': 'primary', 'target': 'basket#0', 'relation': 'under'})

        class DummyEp:
            id = 'ep_inside'
            gripper = 1.0
            directory = Path(tempfile.mkdtemp())

        backend = LiberoBackend(DummyEp(), evaluation=False)
        backend.baselines['soup can#0'] = [0.55, -0.15, 0.05]
        goal = {'all': [{'predicate': 'inside', 'object': 'soup can#0', 'container': 'basket#0'}, {'predicate': 'empty_gripper'}]}
        snap_open = {'gripper_normalized': 0.96, 'last_gripper_command': 'open', 'tcp_xyz': [0.68, 0.18, 0.24]}
        can_in = [{'position_xyz': [0.68, 0.18, 0.06], 'bbox_min_xyz': [0.65, 0.15, 0.01], 'bbox_max_xyz': [0.71, 0.21, 0.11]}]
        can_out = [{'position_xyz': [0.55, -0.15, 0.05], 'bbox_min_xyz': [0.52, -0.18, 0.0], 'bbox_max_xyz': [0.58, -0.12, 0.10]}]
        basket = [{'position_xyz': [0.68, 0.18, 0.05], 'bbox_min_xyz': [0.58, 0.08, 0.0], 'bbox_max_xyz': [0.78, 0.28, 0.10]}]

        with mock.patch.object(backend, '_segment_instances', side_effect=[('agentview', None, can_in), ('agentview', None, basket)]):
            v_ok = backend.verify(goal, snap_open)
        self.assertEqual(v_ok['status'], 'verified')
        self.assertEqual(v_ok['conditions'][0]['reason'], 'public_rgbd_object_inside_container')

        with mock.patch.object(backend, '_segment_instances', side_effect=[('agentview', None, can_out), ('agentview', None, basket)]):
            v_fail = backend.verify(goal, snap_open)
        self.assertEqual(v_fail['status'], 'failed')
        self.assertEqual(v_fail['conditions'][0]['reason'], 'object_not_inside_container')

        # Wide 6.2cm solid object (e.g. soup can / cream cheese box) holds closed jaws at grip_norm=0.78 -> must verify holding!
        snap_wide_hold = {'gripper_normalized': 0.78, 'last_gripper_command': 'closed', 'tcp_xyz': [0.75, 0.03, 0.22]}
        v_hold = backend.verify({'all': [{'predicate': 'holding', 'object': 'soup can#0'}]}, snap_wide_hold)
        self.assertEqual(v_hold['status'], 'verified')
        self.assertEqual(v_hold['conditions'][0]['reason'], 'proprioceptive_jaw_width_and_lift_confirmed')

        # Active multi-view wrist fallback: if overview misses short can inside opaque tall basket (only seeing another can elsewhere), wrist top-down confirms!
        other_can = [{'position_xyz': [0.45, -0.25, 0.05], 'bbox_min_xyz': [0.42, -0.28, 0.0], 'bbox_max_xyz': [0.48, -0.22, 0.10]}]
        with mock.patch.object(
            backend,
            '_segment_instances',
            side_effect=[('agentview', None, other_can), ('agentview', None, basket), ('robot0_eye_in_hand', None, can_in)],
        ):
            v_wrist = backend.verify(goal, snap_open)
        self.assertEqual(v_wrist['status'], 'verified')

    def test_render_crop_sheet_generates_zoomed_contact_sheet(self):
        rgb = np.zeros((480, 640, 3), dtype=np.uint8)
        rgb[100:220, 120:180] = (200, 40, 40)
        rgb[150:260, 300:360] = (40, 180, 80)
        insts = [
            {'uv_bbox': [120, 100, 180, 220], 'score': 0.85, 'extent_xyz': [0.05, 0.05, 0.14]},
            {'uv_bbox': [300, 150, 360, 260], 'score': 0.72, 'extent_xyz': [0.06, 0.06, 0.08]},
        ]
        out_path = Path(tempfile.mkdtemp()) / 'crops.png'
        res = _render_crop_sheet(rgb, insts, out_path)
        self.assertEqual(res, out_path)
        self.assertTrue(out_path.exists())
        self.assertGreater(out_path.stat().st_size, 500)

    def test_articulated_6dof_manifold_and_3d_moved_verifier(self):
        from scipy.spatial.transform import Rotation

        class DummyEp:
            id = 'ep_art'
            gripper = 1.0
            directory = Path(tempfile.mkdtemp())

        backend = LiberoBackend(DummyEp(), evaluation=False)
        cabinet = {'position_xyz': [0.70, -0.25, 0.11], 'bbox_min_xyz': [0.58, -0.34, 0.01], 'bbox_max_xyz': [0.82, -0.15, 0.22]}
        handle = {'position_xyz': [0.70, -0.138, 0.106], 'bbox_min_xyz': [0.66, -0.153, 0.099], 'bbox_max_xyz': [0.74, -0.123, 0.113]}

        # Auto-infer +Y outward pull normal and valid right-handed SO(3) quaternions across all 4 tilt angles
        cands = backend._build_articulated_pull_candidates('drawer handle#2', handle, parent_entry=cabinet, distance_m=0.16)
        self.assertEqual([c['tilt_deg'] for c in cands], [48, 35, 0, 64])
        self.assertEqual(cands[0]['pull_dir_xyz'], [0.0, 1.0, 0.0])
        for c in cands:
            qw = c['quat_wxyz']
            R = Rotation.from_quat([qw[1], qw[2], qw[3], qw[0]]).as_matrix()
            self.assertAlmostEqual(float(np.linalg.det(R)), 1.0, places=4)

        # Also test -X facing drawer (arbitrary orientation generality!)
        cands_x = backend._build_articulated_pull_candidates('drawer handle#0', handle, direction_xy=[-1.0, 0.0], distance_m=0.15)
        self.assertEqual(cands_x[0]['pull_dir_xyz'], [-1.0, 0.0, 0.0])

        # 3D moved verifier must distinguish pulled middle handle (z=0.106 -> y=+0.02) from unmoved bottom/top handles!
        backend.baselines['drawer handle#2'] = [0.70, -0.138, 0.106]
        fresh_after_pull = [
            {'position_xyz': [0.70, -0.138, 0.036]},  # bottom handle unchanged
            {'position_xyz': [0.70, -0.138, 0.175]},  # top handle unchanged
            {'position_xyz': [0.70, +0.022, 0.106]},  # middle handle pulled out 16cm!
        ]
        with mock.patch.object(backend, '_segment_instances', return_value=('agentview', None, fresh_after_pull)):
            v_ok = backend.verify({'all': [{'predicate': 'moved', 'object': 'drawer handle#2', 'min_distance_m': 0.05}]}, {})
        self.assertEqual(v_ok['status'], 'verified')

    def test_articulated_and_push_skill_validation(self):
        profile = default_libero_panda_profile()
        n1, a1 = validate_libero_skill_call(
            profile,
            'execute_articulated_transaction',
            {'arm': 'primary', 'target': 'drawer handle#2', 'parent_object': 'wooden cabinet#0', 'distance_m': 0.16},
        )
        self.assertEqual(n1, 'execute_articulated_transaction')
        self.assertAlmostEqual(a1['distance_m'], 0.16)
        n2, a2 = validate_libero_skill_call(
            profile,
            'execute_push_transaction',
            {'arm': 'primary', 'target': 'plate#0', 'goal_xyz': [0.55, 0.20, 0.01]},
        )
        self.assertEqual(n2, 'execute_push_transaction')
        self.assertEqual(a2['goal_xyz'], [0.55, 0.20, 0.01])
        with self.assertRaises(ValueError):
            validate_libero_skill_call(profile, 'execute_articulated_transaction', {'arm': 'primary', 'target': 'h', 'distance_m': 0.90})

    def test_curation_preferred_grasp_rim_override(self):
        class DummyEp:
            id = 'ep_cur'
            gripper = 1.0
            directory = Path(tempfile.mkdtemp())

        backend = LiberoBackend(DummyEp(), evaluation=False)
        backend.preferred_grasp_rim = 'rim_minus_y'
        bowl = {
            'position_xyz': [0.74, -0.13, 0.18],
            'bbox_min_xyz': [0.69, -0.18, 0.16],
            'bbox_max_xyz': [0.79, -0.08, 0.204],
            'extent_xyz': [0.10, 0.10, 0.044],
        }
        cands = backend._build_grasp_candidates('black bowl#1', bowl, max_candidates=4)
        self.assertEqual(cands[0]['candidate_key'], 'black bowl#1:rim_minus_y')

    def test_same_class_vertical_layers_and_horizontal_lr_ordering(self):
        # 3 vertically stacked drawer handles -> BOTTOM / MIDDLE / TOP
        handles = {
            'drawer handle#0': {'bbox_min_xyz': [0.66, -0.15, 0.165], 'bbox_max_xyz': [0.74, -0.13, 0.185], 'uv_center': [320, 220]},
            'drawer handle#1': {'bbox_min_xyz': [0.66, -0.15, 0.030], 'bbox_max_xyz': [0.74, -0.13, 0.050], 'uv_center': [320, 310]},
            'drawer handle#2': {'bbox_min_xyz': [0.66, -0.15, 0.095], 'bbox_max_xyz': [0.74, -0.13, 0.115], 'uv_center': [320, 265]},
        }
        g_h = compute_spatial_relations(handles)
        self.assertEqual(g_h['per_object']['drawer handle#1']['vertical_layer'], 'bottom')
        self.assertEqual(g_h['per_object']['drawer handle#2']['vertical_layer'], 'middle')
        self.assertEqual(g_h['per_object']['drawer handle#0']['vertical_layer'], 'top')
        self.assertTrue(any('drawer handle#2 is MIDDLE' in s for s in g_h['same_class_ordering']))

        # 2 horizontally separated plates -> LEFT / RIGHT via camera uv_center[0]
        plates = {
            'plate#0': {'bbox_min_xyz': [0.60, -0.22, 0.0], 'bbox_max_xyz': [0.72, -0.10, 0.01], 'uv_center': [430.0, 240.0]},
            'plate#1': {'bbox_min_xyz': [0.60, +0.10, 0.0], 'bbox_max_xyz': [0.72, +0.22, 0.01], 'uv_center': [210.0, 240.0]},
        }
        g_p = compute_spatial_relations(plates)
        self.assertEqual(g_p['per_object']['plate#1']['horizontal_order'], 'left')
        self.assertEqual(g_p['per_object']['plate#0']['horizontal_order'], 'right')
        self.assertTrue(any('plate#1 is LEFT' in s and 'plate#0 is RIGHT' in s for s in g_p['same_class_ordering']))

    def test_multi_object_place_deconfliction_and_articulated_close(self):
        class DummyEp:
            id = 'ep_multi'
            gripper = 1.0
            directory = Path(tempfile.mkdtemp())

        backend = LiberoBackend(DummyEp(), evaluation=False)
        basket = {
            'position_xyz': [0.68, 0.18, 0.05],
            'bbox_min_xyz': [0.58, 0.08, 0.0],
            'bbox_max_xyz': [0.78, 0.28, 0.10],
            'extent_xyz': [0.20, 0.20, 0.10],
        }
        # First placement goes to center (0.68, 0.18)
        c1 = backend._build_place_candidates('basket#0', basket)
        self.assertEqual(c1[0]['applied_deconflict_shift_xy'], [0.0, 0.0])
        # After recording first placement at center, second placement on SAME basket auto-shifts >= 2.4cm away!
        backend.container_placements['basket'] = [[0.68, 0.18]]
        c2 = backend._build_place_candidates('basket#0', basket)
        shift_norm = float(np.linalg.norm(np.array(c2[0]['applied_deconflict_shift_xy'])))
        self.assertGreaterEqual(shift_norm, 0.024)
        # A distant same-class instance (e.g. right plate 60cm from left plate) must get ZERO shift!
        backend.container_placements['plate'] = [[0.50, -0.32]]
        right_plate = {'position_xyz': [0.52, +0.31, 0.01], 'bbox_min_xyz': [0.44, +0.23, 0.0], 'bbox_max_xyz': [0.60, +0.39, 0.02], 'extent_xyz': [0.16, 0.16, 0.02]}
        c_rp = backend._build_place_candidates('plate#1', right_plate)
        self.assertEqual(c_rp[0]['applied_deconflict_shift_xy'], [0.0, 0.0])
        # Rectangular solid box (7.8cm x 4.0cm x 1.6cm) must pick narrow-axis centroid grasp, NOT rim grasp!
        box = {'position_xyz': [0.61, -0.18, 0.028], 'bbox_min_xyz': [0.572, -0.20, 0.020], 'bbox_max_xyz': [0.650, -0.16, 0.036], 'extent_xyz': [0.078, 0.040, 0.016]}
        box_cands = backend._build_grasp_candidates('cream cheese box#0', box)
        self.assertEqual(box_cands[0]['candidate_key'], 'cream cheese box#0:centroid_y')
        # Explicit offset_xy validation and override
        profile = default_libero_panda_profile()
        n, a = validate_libero_skill_call(profile, 'execute_place_transaction', {'arm': 'primary', 'target': 'plate#0', 'offset_xy': [0.0, -0.10]})
        self.assertEqual(a['offset_xy'], [0.0, -0.10])
        c3 = backend._build_place_candidates('basket#0', basket, offset_xy=[0.0, -0.08])
        self.assertAlmostEqual(c3[0]['support_center_xyz'][1], 0.10, places=3)

        # Articulated close action validation & inward push direction reversal
        na, aa = validate_libero_skill_call(profile, 'execute_articulated_transaction', {'arm': 'primary', 'target': 'drawer handle#1', 'action': 'close'})
        self.assertEqual(aa['action'], 'close')
        cabinet = {'position_xyz': [0.70, -0.25, 0.11], 'bbox_min_xyz': [0.58, -0.34, 0.01], 'bbox_max_xyz': [0.82, -0.15, 0.22]}
        handle = {'position_xyz': [0.70, -0.02, 0.04], 'bbox_min_xyz': [0.66, -0.04, 0.03], 'bbox_max_xyz': [0.74, 0.0, 0.05]}
        close_cands = backend._build_articulated_pull_candidates('drawer handle#1', handle, parent_entry=cabinet, distance_m=0.16, action='close')
        self.assertEqual(close_cands[0]['action'], 'close')
        self.assertEqual(close_cands[0]['pull_dir_xyz'], [0.0, -1.0, 0.0])  # inward toward cabinet (-Y)!


if __name__ == '__main__':
    unittest.main()
