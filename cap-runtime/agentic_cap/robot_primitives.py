"""Unified capability-gated upper-body robot primitives contract.

One canonical primitive API table adapts dynamically to any robot via its
declarative RobotProfile capability manifest (never per-model bespoke tables).
"""
import copy
import math


class UnsupportedCapabilityError(ValueError):
    """Raised when a primitive or parameter mode is not supported by this robot."""


PRIMITIVE_SPECS = {
    'localize_3d': dict(
        family='perception',
        description='Locate an open-vocabulary target or pixel in 3D using calibrated RGB-D; returns position, bounds, and surface normal without simulator truth.',
        required_capabilities=['rgbd_perception'],
        parameters=['query'],
        optional_parameters=['camera', 'pixel_uv'],
        requires=[],
        ensures=[],
        effects=[],
    ),
    'propose_contact': dict(
        family='perception',
        description='Generate 3D contact/grasp/push/press pose candidates from public RGB-D observations without executing motion.',
        required_capabilities=['rgbd_perception'],
        parameters=['target', 'mode'],
        optional_parameters=['max_candidates'],
        modes=['grasp', 'place', 'push', 'press'],
        requires=[],
        ensures=[],
        effects=[],
    ),
    'look_at': dict(
        family='perception',
        description='Move an active wrist or head camera to inspect a 3D target point within workspace bounds.',
        required_capabilities=['active_camera'],
        parameters=['target_xyz'],
        optional_parameters=['camera', 'distance_m'],
        requires=[],
        ensures=[],
        effects=[],
    ),
    'move_free': dict(
        family='motion_contact',
        description='Collision-checked free-space motion to a target 6-DoF TCP pose via the motion planner.',
        required_capabilities=['single_arm', 'collision_planner'],
        parameters=['arm', 'target_xyz', 'target_wxyz'],
        optional_parameters=['exclude_object', 'held_bounds_xyz', 'speed_scale'],
        requires=[],
        ensures=[],
        effects=[],
    ),
    'move_compliant': dict(
        family='motion_contact',
        description='Bounded low-speed Cartesian/compliant motion for pushing, pressing, sliding, or gentle contact.',
        required_capabilities=['single_arm'],
        parameters=['arm', 'delta_xyz', 'frame'],
        optional_parameters=['stiffness', 'stop_on_force_n', 'speed_scale'],
        force_gated_parameters=['stop_on_force_n'],
        requires=[],
        ensures=[],
        effects=[],
    ),
    'rotate_tool': dict(
        family='motion_contact',
        description='Bounded single-axis tool rotation for pouring, turning, flipping, or orientation alignment.',
        required_capabilities=['single_arm'],
        parameters=['arm', 'axis', 'angle_rad'],
        optional_parameters=['frame', 'stop_on_torque_nm'],
        force_gated_parameters=['stop_on_torque_nm'],
        requires=[],
        ensures=[],
        effects=[],
    ),
    'control_ee': dict(
        family='motion_contact',
        description='Control end-effector opening, width, force, or dexterous grasp preset with proprioceptive feedback.',
        required_capabilities=['end_effector'],
        parameters=['arm', 'command'],
        optional_parameters=['width_m', 'max_force_n', 'preset'],
        requires=[],
        ensures=[],
        effects=[],
    ),
    'move_sync': dict(
        family='bimanual',
        description='Synchronized multi-arm collision-checked motion with self-collision avoidance.',
        required_capabilities=['bimanual_sync'],
        parameters=['targets'],
        optional_parameters=['speed_scale'],
        requires=[],
        ensures=[],
        effects=[],
    ),
    'carry_bimanual': dict(
        family='bimanual',
        description='Closed-chain dual-arm cooperative transport preserving relative arm pose and internal compliance.',
        required_capabilities=['bimanual_closed_chain'],
        parameters=['arms', 'delta_xyz'],
        optional_parameters=['delta_rpy', 'internal_force_n'],
        requires=[],
        ensures=[],
        effects=[],
    ),
    'hold_stabilize': dict(
        family='bimanual',
        description='Hold or stabilize an object with bounded force on one arm while another arm acts.',
        required_capabilities=['bimanual', 'force_sensing'],
        parameters=['arm', 'axis_xyz', 'target_force_n', 'duration_s'],
        optional_parameters=[],
        requires=[],
        ensures=[],
        effects=[],
    ),
    'retract_safe': dict(
        family='safety_verification',
        description='Retract safely along recorded descent or vertical clearance while strictly preserving gripper state.',
        required_capabilities=['single_arm'],
        parameters=['arm'],
        optional_parameters=['distance_m', 'mode'],
        requires=[],
        ensures=[],
        effects=[],
    ),
    'verify_state': dict(
        family='safety_verification',
        description='Evaluate three-valued public evidence (verified/failed/unknown) from sensors and proprioception.',
        required_capabilities=[],
        parameters=['predicates'],
        optional_parameters=['expectation'],
        requires=[],
        ensures=[],
        effects=[],
    ),
    'run_policy_skill': dict(
        family='learned_policy',
        description='Invoke a registered, safety-bounded local VLA/RL policy skill for contact-rich or deformable segments.',
        required_capabilities=['policy_skills'],
        parameters=['policy_id', 'arm'],
        optional_parameters=['target', 'timeout_s'],
        requires=[],
        ensures=[],
        effects=[],
    ),
}

OUT_OF_BAND_PRIMITIVES = {
    'hold_stop': dict(
        family='safety_verification',
        transport='POST /episodes/{id}/cancel',
        description='Asynchronous owner-confirmed physical hold enforced via hold_ack < hold_serial admission fence.',
    ),
}


def default_panda_profile():
    """Capability manifest for the current single-arm Panda tabletop simulation."""
    return dict(
        profile_version=1,
        embodiment='upper_body_manipulator',
        robot_id='panda_tabletop',
        arms=['primary'],
        end_effectors={
            'primary': dict(
                type='parallel_jaw',
                min_width_m=0.0,
                max_width_m=0.08,
                max_force_n=40.0,
                supports_width_feedback=True,
                supports_force_feedback=False,
                presets=[],
            ),
        },
        rgbd_perception=True,
        active_camera=True,
        grasp_planner=True,
        collision_planner=True,
        force_sensing='none',
        bimanual_sync=False,
        bimanual_closed_chain=False,
        policy_skills=[],
        workspace_bounds_m=dict(
            min=[-0.45, -0.45, 0.72],
            max=[0.45, 0.45, 1.35],
        ),
        limits=dict(
            max_compliant_delta_m=0.25,
            max_rotate_rad=round(math.pi / 2, 6),
            max_retract_m=0.20,
            max_force_n=0.0,
            max_torque_nm=0.0,
        ),
    )


def default_libero_panda_profile():
    """Capability manifest for the single-arm Panda in LIBERO (robot_base frame)."""
    profile = default_panda_profile()
    profile['robot_id'] = 'panda_libero'
    profile['workspace_bounds_m'] = dict(
        min=[0.05, -0.55, -0.05],
        max=[0.95, 0.55, 0.65],
    )
    return profile


def _has_capability(profile, cap):
    arms = profile.get('arms') or []
    if cap == 'single_arm':
        return len(arms) >= 1
    if cap == 'bimanual':
        return len(arms) >= 2
    if cap == 'bimanual_sync':
        return len(arms) >= 2 and bool(profile.get('bimanual_sync'))
    if cap == 'bimanual_closed_chain':
        return len(arms) >= 2 and bool(profile.get('bimanual_closed_chain'))
    if cap == 'end_effector':
        return bool(profile.get('end_effectors'))
    if cap == 'rgbd_perception':
        return bool(profile.get('rgbd_perception'))
    if cap == 'active_camera':
        return bool(profile.get('active_camera'))
    if cap == 'collision_planner':
        return bool(profile.get('collision_planner'))
    if cap == 'force_sensing':
        return profile.get('force_sensing', 'none') != 'none'
    if cap == 'policy_skills':
        return bool(profile.get('policy_skills'))
    return False


def enabled_primitives(profile=None):
    """Resolve the unified primitive API spec against a robot's capability manifest."""
    profile = profile or default_panda_profile()
    has_force = _has_capability(profile, 'force_sensing')
    resolved = {}
    for name, spec in PRIMITIVE_SPECS.items():
        if not all(_has_capability(profile, cap) for cap in spec['required_capabilities']):
            continue
        entry = copy.deepcopy(spec)
        entry['kind'] = 'primitive'
        if not has_force and entry.get('force_gated_parameters'):
            gated = set(entry['force_gated_parameters'])
            entry['optional_parameters'] = [p for p in entry['optional_parameters'] if p not in gated]
            entry['disabled_parameters'] = sorted(gated)
        resolved[name] = entry
    return resolved


def disabled_primitives(profile=None):
    """Explain which canonical primitives are gated off for this robot and why."""
    profile = profile or default_panda_profile()
    out = {}
    for name, spec in PRIMITIVE_SPECS.items():
        missing = [cap for cap in spec['required_capabilities'] if not _has_capability(profile, cap)]
        if missing:
            out[name] = dict(missing_capabilities=missing)
    return out


def _is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _check_vec(value, length, name):
    if not isinstance(value, (list, tuple)) or len(value) != length or not all(_is_number(x) for x in value):
        raise ValueError(f'{name} must be a finite numeric vector of length {length}')
    return [float(x) for x in value]


def _check_in_workspace(xyz, profile, label='target_xyz'):
    bounds = profile.get('workspace_bounds_m') or {}
    lo = bounds.get('min')
    hi = bounds.get('max')
    if lo and hi:
        for i, axis in enumerate(('x', 'y', 'z')):
            if xyz[i] < lo[i] or xyz[i] > hi[i]:
                raise ValueError(f'{label}.{axis}={xyz[i]:.4f} outside workspace bounds [{lo[i]}, {hi[i]}]')


def _check_arm(arm, profile):
    arms = profile.get('arms') or []
    if not isinstance(arm, str) or arm not in arms:
        raise UnsupportedCapabilityError(f'Arm {arm!r} is not available on this robot (available: {arms})')


def _check_quat(value, label='target_wxyz'):
    q = _check_vec(value, 4, label)
    norm = math.sqrt(sum(x * x for x in q))
    if norm < 1e-6:
        raise ValueError(f'{label} must be a non-zero quaternion')
    return [x / norm for x in q]


def validate_primitive_call(profile, name, arguments):
    """Validate and normalize a primitive invocation against capability & safety gates."""
    profile = profile or default_panda_profile()
    if name not in PRIMITIVE_SPECS:
        raise ValueError(f'Unknown primitive {name!r}')
    spec = PRIMITIVE_SPECS[name]
    missing = [cap for cap in spec['required_capabilities'] if not _has_capability(profile, cap)]
    if missing:
        raise UnsupportedCapabilityError(f'Primitive {name!r} requires unsupported capabilities: {missing}')
    if not isinstance(arguments, dict):
        raise ValueError('Primitive arguments must be an object')
    allowed_keys = set(spec['parameters']) | set(spec.get('optional_parameters', []))
    extra = set(arguments) - allowed_keys
    if extra:
        raise ValueError(f'Unsupported arguments for {name!r}: {sorted(extra)}')
    missing_params = set(spec['parameters']) - set(arguments)
    if missing_params:
        raise ValueError(f'Missing required arguments for {name!r}: {sorted(missing_params)}')

    has_force = _has_capability(profile, 'force_sensing')
    for gated in spec.get('force_gated_parameters', []):
        if gated in arguments and arguments[gated] is not None and not has_force:
            raise UnsupportedCapabilityError(f'Parameter {gated!r} on {name!r} requires force_sensing capability')

    limits = profile.get('limits') or {}
    args = copy.deepcopy(arguments)

    if name == 'localize_3d':
        if not isinstance(args['query'], str) or not 1 <= len(args['query'].strip()) <= 128:
            raise ValueError('localize_3d.query must be a non-empty string (<=128 chars)')
        args['query'] = args['query'].strip()
        if 'camera' in args and (not isinstance(args['camera'], str) or not args['camera']):
            raise ValueError('localize_3d.camera must be a non-empty string')
        if 'pixel_uv' in args:
            uv = _check_vec(args['pixel_uv'], 2, 'pixel_uv')
            if uv[0] < 0 or uv[1] < 0:
                raise ValueError('pixel_uv coordinates must be non-negative')
            args['pixel_uv'] = uv

    elif name == 'propose_contact':
        if not isinstance(args['target'], str) or not 1 <= len(args['target'].strip()) <= 128:
            raise ValueError('propose_contact.target must be a non-empty string')
        args['target'] = args['target'].strip()
        if args['mode'] not in spec['modes']:
            raise ValueError(f'propose_contact.mode must be one of {spec["modes"]}')
        if 'max_candidates' in args:
            mc = args['max_candidates']
            if not isinstance(mc, int) or isinstance(mc, bool) or not 1 <= mc <= 8:
                raise ValueError('max_candidates must be an integer in 1..8')

    elif name == 'look_at':
        xyz = _check_vec(args['target_xyz'], 3, 'target_xyz')
        _check_in_workspace(xyz, profile, 'target_xyz')
        args['target_xyz'] = xyz
        if 'distance_m' in args:
            d = args['distance_m']
            if not _is_number(d) or not 0.15 <= float(d) <= 0.80:
                raise ValueError('look_at.distance_m must be in [0.15, 0.80]')
            args['distance_m'] = float(d)

    elif name == 'move_free':
        _check_arm(args['arm'], profile)
        xyz = _check_vec(args['target_xyz'], 3, 'target_xyz')
        _check_in_workspace(xyz, profile, 'target_xyz')
        args['target_xyz'] = xyz
        args['target_wxyz'] = _check_quat(args['target_wxyz'], 'target_wxyz')
        if 'held_bounds_xyz' in args:
            hb = _check_vec(args['held_bounds_xyz'], 3, 'held_bounds_xyz')
            if any(x <= 0 or x > 0.5 for x in hb):
                raise ValueError('held_bounds_xyz extents must be in (0, 0.5]')
            args['held_bounds_xyz'] = hb
        if 'speed_scale' in args:
            sc = args['speed_scale']
            if not _is_number(sc) or not 0.05 <= float(sc) <= 1.0:
                raise ValueError('speed_scale must be in [0.05, 1.0]')
            args['speed_scale'] = float(sc)

    elif name == 'move_compliant':
        _check_arm(args['arm'], profile)
        delta = _check_vec(args['delta_xyz'], 3, 'delta_xyz')
        dist = math.sqrt(sum(x * x for x in delta))
        max_delta = float(limits.get('max_compliant_delta_m', 0.25))
        if dist <= 1e-6 or dist > max_delta + 1e-9:
            raise ValueError(f'move_compliant displacement {dist:.4f}m must be in (0, {max_delta}]')
        args['delta_xyz'] = delta
        if args['frame'] not in {'world', 'tool', 'robot_base'}:
            raise ValueError('move_compliant.frame must be world, tool, or robot_base')
        if 'stiffness' in args and args['stiffness'] not in {'low', 'medium', 'high'}:
            raise ValueError('move_compliant.stiffness must be low, medium, or high')
        if 'speed_scale' in args:
            sc = args['speed_scale']
            if not _is_number(sc) or not 0.05 <= float(sc) <= 0.5:
                raise ValueError('move_compliant.speed_scale must be in [0.05, 0.5]')
            args['speed_scale'] = float(sc)
        if 'stop_on_force_n' in args and args['stop_on_force_n'] is not None:
            f = args['stop_on_force_n']
            max_f = float(limits.get('max_force_n', 30.0))
            if not _is_number(f) or not 0.5 <= float(f) <= max_f:
                raise ValueError(f'stop_on_force_n must be in [0.5, {max_f}]')
            args['stop_on_force_n'] = float(f)

    elif name == 'rotate_tool':
        _check_arm(args['arm'], profile)
        if args['axis'] not in {'x', 'y', 'z'}:
            raise ValueError('rotate_tool.axis must be x, y, or z')
        ang = args['angle_rad']
        max_ang = float(limits.get('max_rotate_rad', math.pi / 2))
        if not _is_number(ang) or abs(float(ang)) < 1e-6 or abs(float(ang)) > max_ang + 1e-6:
            raise ValueError(f'rotate_tool.angle_rad must be non-zero with |angle| <= {max_ang:.4f}')
        args['angle_rad'] = float(ang)
        if 'frame' in args and args['frame'] not in {'tool', 'world'}:
            raise ValueError('rotate_tool.frame must be tool or world')
        if 'stop_on_torque_nm' in args and args['stop_on_torque_nm'] is not None:
            tq = args['stop_on_torque_nm']
            max_tq = float(limits.get('max_torque_nm', 10.0))
            if not _is_number(tq) or not 0.1 <= float(tq) <= max_tq:
                raise ValueError(f'stop_on_torque_nm must be in [0.1, {max_tq}]')
            args['stop_on_torque_nm'] = float(tq)

    elif name == 'control_ee':
        _check_arm(args['arm'], profile)
        ee = (profile.get('end_effectors') or {}).get(args['arm'])
        if not ee:
            raise UnsupportedCapabilityError(f'No end-effector configured for arm {args["arm"]!r}')
        cmd = args['command']
        if cmd not in {'open', 'close', 'width', 'preset'}:
            raise ValueError('control_ee.command must be open, close, width, or preset')
        if cmd == 'width':
            w = args.get('width_m')
            if not _is_number(w) or not ee['min_width_m'] <= float(w) <= ee['max_width_m']:
                raise ValueError(f'width_m must be in [{ee["min_width_m"]}, {ee["max_width_m"]}]')
            args['width_m'] = float(w)
        if cmd == 'preset':
            if ee.get('type') != 'dexterous_hand' or args.get('preset') not in (ee.get('presets') or []):
                raise UnsupportedCapabilityError(f'Preset {args.get("preset")!r} is not supported by end-effector {ee.get("type")!r}')
        if 'max_force_n' in args:
            f = args['max_force_n']
            if not _is_number(f) or not 0.0 < float(f) <= float(ee.get('max_force_n', 40.0)):
                raise ValueError(f'max_force_n must be in (0, {ee.get("max_force_n", 40.0)}]')
            args['max_force_n'] = float(f)

    elif name == 'move_sync':
        targets = args['targets']
        if not isinstance(targets, dict) or len(targets) < 2:
            raise ValueError('move_sync.targets must specify at least 2 arms')
        normalized = {}
        for arm, pose in targets.items():
            _check_arm(arm, profile)
            if not isinstance(pose, dict) or not {'target_xyz', 'target_wxyz'} <= set(pose):
                raise ValueError(f'move_sync target for {arm!r} requires target_xyz and target_wxyz')
            xyz = _check_vec(pose['target_xyz'], 3, f'{arm}.target_xyz')
            _check_in_workspace(xyz, profile, f'{arm}.target_xyz')
            normalized[arm] = dict(target_xyz=xyz, target_wxyz=_check_quat(pose['target_wxyz'], f'{arm}.target_wxyz'))
        args['targets'] = normalized

    elif name == 'carry_bimanual':
        arms = args['arms']
        if not isinstance(arms, list) or len(arms) != 2 or arms[0] == arms[1]:
            raise ValueError('carry_bimanual.arms must be 2 distinct arm IDs')
        for arm in arms:
            _check_arm(arm, profile)
        delta = _check_vec(args['delta_xyz'], 3, 'delta_xyz')
        dist = math.sqrt(sum(x * x for x in delta))
        max_delta = float(limits.get('max_compliant_delta_m', 0.25))
        if dist <= 1e-6 or dist > max_delta + 1e-9:
            raise ValueError(f'carry_bimanual displacement {dist:.4f}m must be in (0, {max_delta}]')
        args['delta_xyz'] = delta

    elif name == 'hold_stabilize':
        _check_arm(args['arm'], profile)
        axis = _check_vec(args['axis_xyz'], 3, 'axis_xyz')
        norm = math.sqrt(sum(x * x for x in axis))
        if norm < 1e-6:
            raise ValueError('hold_stabilize.axis_xyz must be non-zero')
        args['axis_xyz'] = [x / norm for x in axis]
        max_f = float(limits.get('max_force_n', 30.0))
        if not _is_number(args['target_force_n']) or not 0.5 <= float(args['target_force_n']) <= max_f:
            raise ValueError(f'target_force_n must be in [0.5, {max_f}]')
        args['target_force_n'] = float(args['target_force_n'])
        if not _is_number(args['duration_s']) or not 0.1 <= float(args['duration_s']) <= 30.0:
            raise ValueError('duration_s must be in [0.1, 30.0]')
        args['duration_s'] = float(args['duration_s'])

    elif name == 'retract_safe':
        _check_arm(args['arm'], profile)
        mode = args.get('mode', 'vertical_clearance')
        if mode not in {'recorded_path', 'vertical_clearance'}:
            raise ValueError('retract_safe.mode must be recorded_path or vertical_clearance')
        args['mode'] = mode
        max_r = float(limits.get('max_retract_m', 0.20))
        d = args.get('distance_m', 0.10)
        if not _is_number(d) or not 0.02 <= float(d) <= max_r:
            raise ValueError(f'retract_safe.distance_m must be in [0.02, {max_r}]')
        args['distance_m'] = float(d)

    elif name == 'verify_state':
        preds = args['predicates']
        if not isinstance(preds, list) or not 1 <= len(preds) <= 12:
            raise ValueError('verify_state.predicates must be a non-empty list (1..12) of predicate objects')
        normalized_preds = []
        for p in preds:
            if isinstance(p, str):
                parts = [s.strip() for s in p.split(':') if s.strip()]
                if parts == ['empty_gripper']:
                    normalized_preds.append(dict(predicate='empty_gripper'))
                elif len(parts) == 3 and parts[0] == 'on':
                    normalized_preds.append(dict(predicate='on', object=parts[1], support=parts[2]))
                elif len(parts) == 2 and parts[0] in {'holding', 'moved', 'visible', 'geometry'}:
                    normalized_preds.append(dict(predicate=parts[0], object=parts[1]))
                else:
                    raise ValueError(f'Unsupported shorthand predicate {p!r}; pass a predicate object')
            elif isinstance(p, dict) and isinstance(p.get('predicate'), str) and p['predicate']:
                normalized_preds.append(copy.deepcopy(p))
            else:
                raise ValueError('verify_state.predicates must be a non-empty list (1..12) of predicate objects')
        args['predicates'] = normalized_preds
        if 'expectation' in args and (not isinstance(args['expectation'], str) or len(args['expectation']) > 500):
            raise ValueError('verify_state.expectation must be a string (<=500 chars)')

    elif name == 'run_policy_skill':
        _check_arm(args['arm'], profile)
        policies = profile.get('policy_skills') or []
        if args['policy_id'] not in policies:
            raise UnsupportedCapabilityError(f'Policy skill {args["policy_id"]!r} is not registered on this robot')
        if 'timeout_s' in args:
            t = args['timeout_s']
            if not _is_number(t) or not 0.5 <= float(t) <= 60.0:
                raise ValueError('run_policy_skill.timeout_s must be in [0.5, 60.0]')
            args['timeout_s'] = float(t)

    return name, args
