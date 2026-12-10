"""Tests for unified capability-gated upper-body robot primitives."""
import copy
import os
import tempfile
import time
import unittest
from unittest.mock import patch

from agentic_cap.core import Manager
from agentic_cap.robot_primitives import (
    PRIMITIVE_SPECS,
    UnsupportedCapabilityError,
    default_panda_profile,
    disabled_primitives,
    enabled_primitives,
    validate_primitive_call,
)
from agentic_cap.tabletop_domain import compile_skill, enabled_skills, validate_plan
from agentic_cap.tabletop_fixture import TabletopFixtureBackend
from agentic_cap.tabletop_scene import public_catalog, system_description


def until(predicate, timeout=5.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if predicate():
            return
        time.sleep(0.02)
    raise AssertionError('Condition timed out')


def ur5_ft_profile():
    p = default_panda_profile()
    p['robot_id'] = 'ur5e_ft_d405'
    p['force_sensing'] = 'wrist_ft'
    p['limits']['max_force_n'] = 30.0
    p['limits']['max_torque_nm'] = 8.0
    return p


def dual_arm_humanoid_profile():
    p = ur5_ft_profile()
    p['robot_id'] = 'dual_arm_upper_body'
    p['arms'] = ['left', 'right']
    p['end_effectors'] = {
        'left': dict(type='dexterous_hand', min_width_m=0.0, max_width_m=0.10, max_force_n=25.0,
                     supports_width_feedback=True, supports_force_feedback=True, presets=['pinch', 'power', 'hook']),
        'right': dict(type='dexterous_hand', min_width_m=0.0, max_width_m=0.10, max_force_n=25.0,
                      supports_width_feedback=True, supports_force_feedback=True, presets=['pinch', 'power', 'hook']),
    }
    p['bimanual_sync'] = True
    p['bimanual_closed_chain'] = True
    p['policy_skills'] = ['insert_usb']
    return p


class CapabilityGatingTests(unittest.TestCase):
    def test_single_spec_adapts_across_three_robot_profiles(self):
        panda = default_panda_profile()
        ur5 = ur5_ft_profile()
        humanoid = dual_arm_humanoid_profile()

        panda_prims = enabled_primitives(panda)
        self.assertIn('move_free', panda_prims)
        self.assertIn('move_compliant', panda_prims)
        self.assertNotIn('stop_on_force_n', panda_prims['move_compliant']['optional_parameters'])
        self.assertIn('stop_on_force_n', panda_prims['move_compliant']['disabled_parameters'])
        self.assertNotIn('move_sync', panda_prims)
        self.assertNotIn('carry_bimanual', panda_prims)
        self.assertNotIn('run_policy_skill', panda_prims)
        self.assertIn('move_sync', disabled_primitives(panda))

        ur5_prims = enabled_primitives(ur5)
        self.assertIn('stop_on_force_n', ur5_prims['move_compliant']['optional_parameters'])
        self.assertNotIn('carry_bimanual', ur5_prims)

        humanoid_prims = enabled_primitives(humanoid)
        self.assertEqual(set(humanoid_prims), set(PRIMITIVE_SPECS))

    def test_capability_and_safety_gates_reject_unsafe_or_unsupported_calls(self):
        panda = default_panda_profile()
        with self.assertRaises(UnsupportedCapabilityError):
            validate_primitive_call(panda, 'carry_bimanual', dict(arms=['left', 'right'], delta_xyz=[0.0, 0.0, 0.05]))
        with self.assertRaises(UnsupportedCapabilityError):
            validate_primitive_call(panda, 'move_compliant', dict(arm='primary', delta_xyz=[0.0, 0.0, -0.05], frame='world', stop_on_force_n=10.0))
        with self.assertRaises(UnsupportedCapabilityError):
            validate_primitive_call(panda, 'control_ee', dict(arm='primary', command='preset', preset='pinch'))
        with self.assertRaises(ValueError):
            validate_primitive_call(panda, 'move_free', dict(arm='primary', target_xyz=[5.0, 0.0, 0.9], target_wxyz=[0.0, 0.0, 1.0, 0.0]))
        with self.assertRaises(ValueError):
            validate_primitive_call(panda, 'move_compliant', dict(arm='primary', delta_xyz=[0.5, 0.0, 0.0], frame='world'))
        with self.assertRaises(ValueError):
            validate_primitive_call(panda, 'rotate_tool', dict(arm='primary', axis='z', angle_rad=3.0))

        ur5 = ur5_ft_profile()
        _, clean = validate_primitive_call(ur5, 'move_compliant', dict(arm='primary', delta_xyz=[0.0, 0.0, -0.05], frame='world', stop_on_force_n=10.0))
        self.assertEqual(clean['stop_on_force_n'], 10.0)

        humanoid = dual_arm_humanoid_profile()
        _, clean_ee = validate_primitive_call(humanoid, 'control_ee', dict(arm='left', command='preset', preset='pinch'))
        self.assertEqual(clean_ee['preset'], 'pinch')
        _, clean_pol = validate_primitive_call(humanoid, 'run_policy_skill', dict(policy_id='insert_usb', arm='right'))
        self.assertEqual(clean_pol['policy_id'], 'insert_usb')

    def test_default_flag_off_preserves_existing_contract(self):
        with patch.dict(os.environ, {'TABLETOP_UNIVERSAL_PRIMITIVES': '0'}):
            desc = system_description()
            self.assertNotIn('primitives', desc)
            self.assertNotIn('move_compliant', enabled_skills())

    def test_flag_on_exposes_manifest_and_compiles_ast_safe_code(self):
        with patch.dict(os.environ, {'TABLETOP_UNIVERSAL_PRIMITIVES': '1'}):
            desc = system_description()
            self.assertIn('capabilities', desc)
            self.assertIn('move_compliant', desc['primitives'])
            self.assertNotIn('move_sync', desc['primitives'])
            code, contract = compile_skill(
                dict(name='move_compliant', arguments=dict(arm='primary', delta_xyz=[0.0, 0.0, -0.05], frame='world')),
                public_catalog(),
            )
            self.assertIn("move_compliant(arm='primary'", code)
            self.assertNotIn('**', code)
            self.assertIsNone(contract)


class PrimitiveEpisodeExecutionTests(unittest.TestCase):
    def setUp(self):
        self.env_patch = patch.dict(os.environ, {'TABLETOP_UNIVERSAL_PRIMITIVES': '1'})
        self.env_patch.start()
        self.temp = tempfile.TemporaryDirectory()
        self.manager = Manager(self.temp.name, TabletopFixtureBackend)
        s = self.manager.create('prim-ep', seed=201,
                                goal={'all': [dict(predicate='empty_gripper')]}, scene='tabletop_v1')
        self.e = self.manager.episodes[s['id']]
        until(lambda: self.e.snapshot and self.e.status == 'ready')

    def tearDown(self):
        self.e.close()
        self.temp.cleanup()
        self.env_patch.stop()

    def execute_node(self, plan_node):
        sys_state = self.e.observe()['system']
        n = next(x for x in sys_state['task']['nodes'] if x['plan_node'] == plan_node)
        sid = self.e.execute_skill(f'exec-{plan_node}', self.e.revision, sys_state['state_id'], n['id'],
                                   dict(name=n['skills'][0], arguments=n['arguments']))
        until(lambda: self.e.active is None)
        return self.e.segments[sid]

    def test_unseen_push_and_press_sequence_executes_through_runtime_guards(self):
        plan = dict(nodes=[
            dict(id='loc', skill=dict(name='localize_3d', arguments=dict(query='red button')), depends_on=[]),
            dict(id='prop', skill=dict(name='propose_contact', arguments=dict(target='red button', mode='press')), depends_on=['loc']),
            dict(id='approach', skill=dict(name='move_free', arguments=dict(arm='primary', target_xyz=[0.0, 0.0, 0.95], target_wxyz=[0.0, 0.0, 1.0, 0.0])), depends_on=['prop']),
            dict(id='press', skill=dict(name='move_compliant', arguments=dict(arm='primary', delta_xyz=[0.0, 0.0, -0.05], frame='world')), depends_on=['approach']),
            dict(id='retreat', skill=dict(name='retract_safe', arguments=dict(arm='primary', distance_m=0.08, mode='vertical_clearance')), depends_on=['press']),
            dict(id='check', skill=dict(name='verify_state', arguments=dict(predicates=[dict(predicate='empty_gripper')])), depends_on=['retreat']),
        ])
        self.e.submit_plan('plan-press', self.e.revision, plan)
        sys0 = self.e.observe()['system']
        self.assertEqual([n['status'] for n in sys0['task']['nodes']], ['ready', 'blocked', 'blocked', 'blocked', 'blocked', 'blocked'])

        for step_id in ('loc', 'prop', 'approach', 'press', 'retreat', 'check'):
            seg = self.execute_node(step_id)
            self.assertEqual(seg['execution'], 'completed', msg=f'{step_id}: {seg.get("error")}')
            self.assertEqual(seg['node_verification']['status'], 'verified')

    def test_occluded_localize_3d_returns_unknown_and_blocks_downstream_motion(self):
        self.e.backend.occluded = True
        plan = dict(nodes=[
            dict(id='loc', skill=dict(name='localize_3d', arguments=dict(query='drawer handle')), depends_on=[]),
            dict(id='move', skill=dict(name='move_free', arguments=dict(arm='primary', target_xyz=[0.0, 0.0, 0.95], target_wxyz=[0.0, 0.0, 1.0, 0.0])), depends_on=['loc']),
        ])
        self.e.submit_plan('plan-occ', self.e.revision, plan)
        seg = self.execute_node('loc')
        self.assertEqual(seg['node_verification']['status'], 'unknown')
        sys_after = self.e.observe()['system']
        move_node = next(x for x in sys_after['task']['nodes'] if x['plan_node'] == 'move')
        self.assertEqual(move_node['status'], 'blocked')


    def test_verify_state_normalizes_shorthand_and_moved_predicate_uses_public_rgbd(self):
        from agentic_cap.tabletop_sensors import verify as verify_public
        panda = default_panda_profile()
        _, clean = validate_primitive_call(panda, 'verify_state', dict(predicates=['empty_gripper', 'moved:block_a']))
        self.assertEqual(clean['predicates'], [dict(predicate='empty_gripper'), dict(predicate='moved', object='block_a')])

        now = time.time()
        ref = {'block_a': dict(surface_median_xyz=[0.0, 0.0, 0.825])}
        snap_same = dict(captured_at=now, control_step=10, gripper_joint_positions=[0.04, 0.04],
                         objects={'block_a': dict(status='available', captured_at=now, surface_median_xyz=[0.005, 0.0, 0.825])})
        self.assertEqual(verify_public({'all': [dict(predicate='moved', object='block_a', min_distance_m=0.03)]},
                                       snap_same, [snap_same], ref)['status'], 'failed')

        snap_moved = dict(captured_at=now, control_step=20, gripper_joint_positions=[0.04, 0.04],
                          objects={'block_a': dict(status='available', captured_at=now, surface_median_xyz=[0.055, 0.0, 0.825])})
        res = verify_public({'all': [dict(predicate='moved', object='block_a', min_distance_m=0.03)]},
                            snap_moved, [snap_moved], ref)
        self.assertEqual(res['status'], 'verified')
        self.assertGreaterEqual(res['conditions'][0]['metrics']['displacement_xy_m'], 0.05)


if __name__ == '__main__':
    unittest.main()
