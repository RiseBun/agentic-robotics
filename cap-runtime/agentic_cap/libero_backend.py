"""Continuous LIBERO backend with open-vocabulary SAM3/GraspNet/cuRobo and 3-valued public verification.

Only initialize/step/capture/close touch the LIBERO simulator, exclusively on the
sole physics owner thread. Policy/primitive tools consume copied public RGB-D
observations and provider-issued trajectories. Simulator success/reward is
written strictly offline to evaluation-private.jsonl and never exposed online.
"""
import copy
import hashlib
import json
import math
import os
import re
import threading
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation

from .core import Episode, Halt, StaleRevision, plain
from .spatial_relations import compute_spatial_relations
from .robot_primitives import (
    OUT_OF_BAND_PRIMITIVES,
    PRIMITIVE_SPECS,
    _check_in_workspace,
    default_libero_panda_profile,
    disabled_primitives,
    enabled_primitives,
    validate_primitive_call,
)

LIBERO_LIMITS = dict(decisions=42, calls=120, motion_steps=10000, wall_seconds=720)
VALID_PREDICATES = {'holding', 'on', 'inside', 'empty_gripper', 'moved'}
ID_RE = re.compile(r'^[A-Za-z][A-Za-z0-9_-]{0,63}$')

TRANSACTIONAL_PRIMITIVE_SPECS = {
    'execute_grasp_transaction': dict(
        family='transactional_macro',
        kind='primitive',
        description='Atomic self-healing grasp transaction (open -> approach -> narrow-corridor descend -> close -> lift -> 3-valued holding check) with bounded local candidate retry and feasibility tabu pruning.',
        required_capabilities=['single_arm', 'end_effector', 'rgbd_perception', 'collision_planner'],
        parameters=['arm', 'target'],
        optional_parameters=['max_retries'],
        requires=[],
        ensures=[],
        effects=[],
    ),
    'execute_place_transaction': dict(
        family='transactional_macro',
        kind='primitive',
        description='Atomic center-aligned placement transaction (approach -> narrow-corridor descend -> release -> retract -> 3-valued on/inside + empty_gripper check with active occlusion retry and automatic multi-object de-confliction).',
        required_capabilities=['single_arm', 'end_effector', 'rgbd_perception', 'collision_planner'],
        parameters=['arm', 'target'],
        optional_parameters=['held_object', 'clearance_m', 'relation', 'offset_xy'],
        requires=[],
        ensures=[],
        effects=[],
    ),
    'execute_articulated_transaction': dict(
        family='transactional_macro',
        kind='primitive',
        description='Embodiment-aware 6-DoF articulated open/close transaction (S1 samples multi-tilt SO(3) handle grasps to pull open or closes jaws to push shut along inferred/specified outward axis, then verifies handle displacement).',
        required_capabilities=['single_arm', 'end_effector', 'rgbd_perception', 'collision_planner'],
        parameters=['arm', 'target'],
        optional_parameters=['parent_object', 'distance_m', 'direction_xy', 'max_retries', 'action'],
        requires=[],
        ensures=[],
        effects=[],
    ),
    'execute_push_transaction': dict(
        family='transactional_macro',
        kind='primitive',
        description='Embodiment-aware contact push transaction (closes jaws as pusher, searches feasible direct or 2-leg obstacle-clearing push trajectories via URDF + cuRobo, pushes target toward goal_xyz, retracts, and verifies 3D displacement).',
        required_capabilities=['single_arm', 'end_effector', 'rgbd_perception', 'collision_planner'],
        parameters=['arm', 'target', 'goal_xyz'],
        optional_parameters=['clearance_z'],
        requires=[],
        ensures=[],
        effects=[],
    ),
    'execute_learned_skill': dict(
        family='transactional_macro',
        kind='primitive',
        description='Fast 20Hz System-1 neural motor skill (ACT / Diffusion) from SkillLibrary with non-privileged 3-valued public verification gate & safe clear-view retract for instant Slow-Brain S2 fallback on failure/OOD.',
        required_capabilities=['single_arm', 'end_effector', 'rgbd_perception'],
        parameters=['arm', 'skill_id'],
        optional_parameters=['max_steps'],
        requires=[],
        ensures=[],
        effects=[],
    ),
}

_SKILL_LIB_CACHE = {}



def validate_libero_skill_call(profile, name, arguments):
    """Validate atomic universal primitives OR contracted transactional macro-primitives."""
    if name in TRANSACTIONAL_PRIMITIVE_SPECS:
        spec = TRANSACTIONAL_PRIMITIVE_SPECS[name]
        if not isinstance(arguments, dict):
            raise ValueError('Primitive arguments must be an object')
        allowed = set(spec['parameters']) | set(spec['optional_parameters'])
        extra = set(arguments) - allowed
        if extra:
            raise ValueError(f'Unsupported arguments for {name!r}: {sorted(extra)}')
        missing = set(spec['parameters']) - set(arguments)
        if missing:
            raise ValueError(f'Missing required arguments for {name!r}: {sorted(missing)}')
        args = copy.deepcopy(arguments)
        arms = (profile or default_libero_panda_profile()).get('arms') or ['primary']
        if args['arm'] not in arms:
            raise ValueError(f'Unknown arm {args["arm"]!r}')
        if name == 'execute_learned_skill':
            if not isinstance(args['skill_id'], str) or not 1 <= len(args['skill_id'].strip()) <= 128:
                raise ValueError('execute_learned_skill.skill_id must be a non-empty string')
            args['skill_id'] = args['skill_id'].strip()
            if 'max_steps' in args:
                ms = args['max_steps']
                if not isinstance(ms, int) or isinstance(ms, bool) or not 40 <= ms <= 800:
                    raise ValueError('execute_learned_skill.max_steps must be an int in 40..800')
            return name, args
        if not isinstance(args['target'], str) or not 1 <= len(args['target'].strip()) <= 128:
            raise ValueError(f'{name}.target must be a non-empty string')
        args['target'] = args['target'].strip()
        if name == 'execute_grasp_transaction' and 'max_retries' in args:
            mr = args['max_retries']
            if not isinstance(mr, int) or isinstance(mr, bool) or not 1 <= mr <= 4:
                raise ValueError('max_retries must be an integer in 1..4')
        if name == 'execute_place_transaction':
            if 'held_object' in args and (not isinstance(args['held_object'], str) or not args['held_object'].strip()):
                raise ValueError('held_object must be a non-empty string')
            if 'held_object' in args:
                args['held_object'] = args['held_object'].strip()
            if 'clearance_m' in args:
                c = args['clearance_m']
                if not isinstance(c, (int, float)) or isinstance(c, bool) or not 0.03 <= float(c) <= 0.20:
                    raise ValueError('clearance_m must be in [0.03, 0.20]')
                args['clearance_m'] = float(c)
            if 'relation' in args:
                if args['relation'] not in {'on', 'inside'}:
                    raise ValueError('relation must be "on" or "inside"')
            if 'offset_xy' in args:
                oxy = args['offset_xy']
                if not isinstance(oxy, list) or len(oxy) != 2 or not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in oxy):
                    raise ValueError('offset_xy must be [dx, dy]')
                if not (-0.15 <= float(oxy[0]) <= 0.15 and -0.15 <= float(oxy[1]) <= 0.15):
                    raise ValueError('offset_xy values must be in [-0.15, 0.15]')
                args['offset_xy'] = [float(oxy[0]), float(oxy[1])]
        if name == 'execute_articulated_transaction':
            if 'action' in args:
                if args['action'] not in {'open', 'close'}:
                    raise ValueError('action must be "open" or "close"')
            if 'parent_object' in args:
                if not isinstance(args['parent_object'], str) or not args['parent_object'].strip():
                    raise ValueError('parent_object must be a non-empty string')
                args['parent_object'] = args['parent_object'].strip()
            if 'distance_m' in args:
                d = args['distance_m']
                if not isinstance(d, (int, float)) or isinstance(d, bool) or not 0.04 <= float(d) <= 0.30:
                    raise ValueError('distance_m must be in [0.04, 0.30]')
                args['distance_m'] = float(d)
            if 'direction_xy' in args:
                dxy = args['direction_xy']
                if not isinstance(dxy, list) or len(dxy) != 2 or not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in dxy):
                    raise ValueError('direction_xy must be [dx, dy]')
                norm = math.hypot(float(dxy[0]), float(dxy[1]))
                if norm < 1e-4:
                    raise ValueError('direction_xy must be non-zero')
                args['direction_xy'] = [float(dxy[0]) / norm, float(dxy[1]) / norm]
            if 'max_retries' in args:
                mr = args['max_retries']
                if not isinstance(mr, int) or isinstance(mr, bool) or not 1 <= mr <= 4:
                    raise ValueError('max_retries must be an integer in 1..4')
        if name == 'execute_push_transaction':
            gxyz = args['goal_xyz']
            if not isinstance(gxyz, list) or len(gxyz) != 3 or not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in gxyz):
                raise ValueError('goal_xyz must be [x, y, z]')
            _check_in_workspace([float(v) for v in gxyz], profile or default_libero_panda_profile(), 'push_goal_xyz')
            args['goal_xyz'] = [float(v) for v in gxyz]
            if 'clearance_z' in args:
                cz = args['clearance_z']
                if not isinstance(cz, (int, float)) or isinstance(cz, bool) or not 0.005 <= float(cz) <= 0.15:
                    raise ValueError('clearance_z must be in [0.005, 0.15]')
                args['clearance_z'] = float(cz)
        return name, args
    return validate_primitive_call(profile, name, arguments)


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def _base_query(name):
    """Strip instance tag '#0', '#1' to obtain the semantic class prompt."""
    return str(name).split('#', 1)[0].strip()


def _pose_to_matrix(pose):
    T = np.eye(4, dtype=np.float64)
    q = np.asarray(pose.quaternion_wxyz, dtype=np.float64)
    T[:3, :3] = Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()
    T[:3, 3] = np.asarray(pose.position, dtype=np.float64)
    return T


def _project_cam(cam, mask=None):
    """Project calibrated CameraObservation RGB-D pixels into camera and robot_base frames."""
    K = np.asarray(cam.intrinsics, dtype=np.float64)
    T = _pose_to_matrix(cam.camera_pose)
    depth = np.asarray(cam.depth_m, dtype=np.float64)
    valid = np.isfinite(depth) & (depth > 0.05) & (depth < 3.0)
    if mask is not None:
        valid = valid & np.asarray(mask, dtype=bool)
    ys, xs = np.nonzero(valid)
    if len(xs) == 0:
        empty = np.zeros((0, 3), dtype=np.float64)
        return empty, empty
    z = depth[valid]
    pts_cam = np.stack([(xs - K[0, 2]) * z / K[0, 0], (ys - K[1, 2]) * z / K[1, 1], z], axis=1)
    pts_base = pts_cam @ T[:3, :3].T + T[:3, 3]
    return pts_cam, pts_base


def _measure_mask_geometry(cam, mask):
    """Compute conservative 3D surface geometry from public RGB-D mask in robot_base frame."""
    mask_bool = np.asarray(mask, dtype=bool)
    _, pts = _project_cam(cam, mask_bool)
    if len(pts) < 24:
        return dict(status='unknown', reason='insufficient_segment_depth', point_count=int(len(pts)))
    lo, hi = np.quantile(pts, [0.02, 0.98], axis=0)
    center = (lo + hi) / 2.0
    median = np.median(pts, axis=0)
    extent = hi - lo
    try:
        vals, vecs = np.linalg.eigh(np.cov(pts.T))
        normal = vecs[:, 0]
        if normal[2] < 0:
            normal = -normal
    except Exception:
        normal = np.array([0.0, 0.0, 1.0])
    ys, xs = np.nonzero(mask_bool)
    uv_center = [float(np.mean(xs)), float(np.mean(ys))]
    uv_bbox = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]
    return dict(
        status='available',
        position_xyz=center.tolist(),
        median_xyz=median.tolist(),
        bbox_min_xyz=lo.tolist(),
        bbox_max_xyz=hi.tolist(),
        extent_xyz=extent.tolist(),
        surface_normal_xyz=normal.tolist(),
        point_count=int(len(pts)),
        pixel_count=int(mask_bool.sum()),
        uv_center=uv_center,
        uv_bbox=uv_bbox,
    )


def _mask_iou(a, b):
    inter = int(np.logical_and(a, b).sum())
    if inter == 0:
        return 0.0
    union = int(np.logical_or(a, b).sum())
    return inter / max(1, union)


def _render_som_image(rgb, instances, out_path):
    """Draw public Set-of-Mark tags (#0, #1, ...) strictly from SAM3 masks (zero simulator truth)."""
    img = Image.fromarray(np.asarray(rgb, dtype=np.uint8)).convert('RGB')
    draw = ImageDraw.Draw(img)
    palette = [(255, 64, 64), (40, 220, 90), (60, 150, 255), (255, 200, 30), (220, 80, 240)]
    for idx, inst in enumerate(instances):
        color = palette[idx % len(palette)]
        x0, y0, x1, y1 = inst['uv_bbox']
        cx, cy = inst['uv_center']
        draw.rectangle([x0, y0, x1, y1], outline=color, width=2)
        tag = f"#{idx}"
        tx = max(2, min(img.width - 24, int(cx) - 8))
        ty = max(2, min(img.height - 14, y0 - 12 if y0 > 14 else y1 + 2))
        draw.rectangle([tx - 2, ty - 1, tx + 20, ty + 11], fill=(0, 0, 0))
        draw.text((tx, ty), tag, fill=color)
    img.save(out_path)


def _render_crop_sheet(rgb, instances, out_path, tile_size=192):
    """Render a side-by-side zoomed high-res crop contact sheet (#0, #1, ...) strictly from public SAM3 masks."""
    if not instances:
        return None
    img = Image.fromarray(np.asarray(rgb, dtype=np.uint8)).convert('RGB')
    iw, ih = img.size
    palette = [(255, 80, 80), (50, 225, 100), (70, 165, 255), (255, 205, 45), (225, 95, 245), (80, 230, 220)]
    n = len(instances)
    cols = min(3, n)
    rows = (n + cols - 1) // cols
    hdr_h = 22
    pad_px = 6
    cw = cols * (tile_size + pad_px) + pad_px
    ch = rows * (tile_size + hdr_h + pad_px) + pad_px
    sheet = Image.new('RGB', (cw, ch), (18, 20, 24))
    draw = ImageDraw.Draw(sheet)
    for idx, inst in enumerate(instances):
        x0, y0, x1, y1 = inst['uv_bbox']
        bw, bh = max(8, x1 - x0), max(8, y1 - y0)
        mx, my = int(bw * 0.25) + 4, int(bh * 0.25) + 4
        cx0, cy0 = max(0, x0 - mx), max(0, y0 - my)
        cx1, cy1 = min(iw, x1 + mx), min(ih, y1 + my)
        crop = img.crop((cx0, cy0, max(cx0 + 4, cx1), max(cy0 + 4, cy1)))
        # Preserve aspect ratio inside tile_size x tile_size
        scale = min(tile_size / max(1, crop.width), tile_size / max(1, crop.height))
        nw, nh = max(8, int(round(crop.width * scale))), max(8, int(round(crop.height * scale)))
        crop_resized = crop.resize((nw, nh), Image.Resampling.LANCZOS)
        r, c = divmod(idx, cols)
        ox = pad_px + c * (tile_size + pad_px)
        oy = pad_px + r * (tile_size + hdr_h + pad_px)
        color = palette[idx % len(palette)]
        draw.rectangle([ox, oy, ox + tile_size, oy + hdr_h + tile_size], outline=color, width=2)
        ext = inst.get('extent_xyz') or [0.0, 0.0, 0.0]
        label = f"#{idx} s={inst.get('score', 0):.2f} {ext[0]*100:.0f}x{ext[1]*100:.0f}x{ext[2]*100:.0f}cm"
        draw.rectangle([ox + 1, oy + 1, ox + tile_size - 1, oy + hdr_h], fill=(28, 32, 38))
        draw.text((ox + 5, oy + 5), label, fill=color)
        sheet.paste(crop_resized, (ox + (tile_size - nw) // 2, oy + hdr_h + (tile_size - nh) // 2))
    sheet.save(out_path)
    return out_path


def libero_system_description(profile=None, task_meta=None):
    resolved = copy.deepcopy(profile) if profile is not None else default_libero_panda_profile()
    desc = dict(
        schema=2,
        role='simulation',
        embodiment='libero',
        robot=dict(
            id=resolved['robot_id'],
            arms=list(resolved['arms']),
            joint_count=7,
            gripper='parallel_jaw',
            frame='robot_base',
            position_units='meters',
            quaternion='wxyz',
        ),
        sensors=[
            dict(id='agentview', alias='overview', kind='rgbd', mount='fixed', calibration_required=True),
            dict(id='robot0_eye_in_hand', alias='wrist', kind='rgbd', mount='end_effector', calibration_required=True),
        ],
        supported_predicates=sorted(VALID_PREDICATES),
        control=dict(
            owner='Runtime physics loop',
            stop='hold measured joints and preserve gripper; confirm before reporting',
        ),
        capabilities=resolved,
        primitives=enabled_primitives(resolved),
        transactional_primitives=copy.deepcopy(TRANSACTIONAL_PRIMITIVE_SPECS),
        disabled_primitives=disabled_primitives(resolved),
        out_of_band_primitives=copy.deepcopy(OUT_OF_BAND_PRIMITIVES),
    )
    if task_meta:
        desc['task'] = copy.deepcopy(task_meta)
    return desc


def validate_libero_condition(condition):
    if not isinstance(condition, dict):
        raise ValueError('Goal condition must be an object')
    pred = condition.get('predicate')
    if pred not in VALID_PREDICATES:
        raise ValueError(f'Unsupported LIBERO predicate {pred!r}')
    if pred == 'empty_gripper':
        if set(condition) != {'predicate'}:
            raise ValueError('empty_gripper takes no extra fields')
        return dict(predicate='empty_gripper')
    if pred == 'holding':
        if set(condition) != {'predicate', 'object'} or not isinstance(condition.get('object'), str) or not condition['object'].strip():
            raise ValueError('holding requires a non-empty object string')
        return dict(predicate='holding', object=condition['object'].strip())
    if pred == 'on':
        if set(condition) != {'predicate', 'object', 'support'}:
            raise ValueError('on requires object and support strings')
        obj, sup = condition.get('object'), condition.get('support')
        if not isinstance(obj, str) or not obj.strip() or not isinstance(sup, str) or not sup.strip() or obj.strip() == sup.strip():
            raise ValueError('on requires distinct non-empty object and support strings')
        return dict(predicate='on', object=obj.strip(), support=sup.strip())
    if pred == 'inside':
        if set(condition) != {'predicate', 'object', 'container'}:
            raise ValueError('inside requires object and container strings')
        obj, cont = condition.get('object'), condition.get('container')
        if not isinstance(obj, str) or not obj.strip() or not isinstance(cont, str) or not cont.strip() or obj.strip() == cont.strip():
            raise ValueError('inside requires distinct non-empty object and container strings')
        return dict(predicate='inside', object=obj.strip(), container=cont.strip())
    if pred == 'moved':
        extra = set(condition) - {'predicate', 'object', 'min_distance_m'}
        if extra or not isinstance(condition.get('object'), str) or not condition['object'].strip():
            raise ValueError('moved requires object and optional min_distance_m')
        out = dict(predicate='moved', object=condition['object'].strip())
        if 'min_distance_m' in condition:
            d = condition['min_distance_m']
            if not isinstance(d, (int, float)) or isinstance(d, bool) or not 0.01 <= float(d) <= 0.50:
                raise ValueError('moved.min_distance_m must be in [0.01, 0.50]')
            out['min_distance_m'] = float(d)
        return out
    raise ValueError(f'Unsupported predicate {pred!r}')


def validate_libero_goal(goal):
    if not isinstance(goal, dict) or set(goal) != {'all'} or not isinstance(goal['all'], list) or not 1 <= len(goal['all']) <= 12:
        raise ValueError('LIBERO goal requires {all: [1..12 conditions]}')
    conds = [validate_libero_condition(c) for c in goal['all']]
    return {'all': conds}


class LiberoSystem:
    """Dynamic plan and 3-valued evidence publisher for open-vocabulary LIBERO scenes."""

    def __init__(self, episode_id, profile=None):
        self.episode_id = episode_id
        self.profile = copy.deepcopy(profile) if profile is not None else default_libero_panda_profile()
        self.goal_version = 1
        self.plan_version = 0
        self.plan = {'nodes': []}
        self.latest = None
        self.cuts = {}

    def change_goal(self):
        self.goal_version += 1
        self.plan_version += 1
        self.plan = {'nodes': []}
        self.latest = None
        self.cuts = {}

    def set_plan(self, plan):
        if not isinstance(plan, dict) or set(plan) != {'nodes'} or not isinstance(plan['nodes'], list) or not 1 <= len(plan['nodes']) <= 24:
            raise ValueError('Plan requires {nodes: [1..24 nodes]}')
        nodes = []
        ids = set()
        for row in plan['nodes']:
            if not isinstance(row, dict) or set(row) - {'id', 'skill', 'depends_on', 'title'} or not {'id', 'skill'} <= set(row):
                raise ValueError('Plan nodes accept id, skill, depends_on, title only')
            ident = row['id']
            if not isinstance(ident, str) or not ID_RE.fullmatch(ident) or ident in ids:
                raise ValueError('Invalid or duplicate node ID')
            skill = row['skill']
            if not isinstance(skill, dict) or set(skill) != {'name', 'arguments'}:
                raise ValueError('Skill must have name and arguments')
            name, args = validate_libero_skill_call(self.profile, skill['name'], skill['arguments'])
            deps = row.get('depends_on', [])
            if not isinstance(deps, list) or len(deps) != len(set(deps)) or any(not isinstance(d, str) for d in deps):
                raise ValueError('Invalid dependency list')
            title = row.get('title', name)
            if not isinstance(title, str) or len(title) > 500:
                raise ValueError('Invalid node title')
            nodes.append(dict(id=ident, title=title, skill=dict(name=name, arguments=args), depends_on=deps))
            ids.add(ident)
        graph = {n['id']: n['depends_on'] for n in nodes}
        visiting, visited = set(), set()

        def visit(nid):
            if nid not in graph or nid in visiting:
                raise ValueError('Unknown or cyclic plan dependency')
            if nid in visited:
                return
            visiting.add(nid)
            for dep in graph[nid]:
                visit(dep)
            visiting.remove(nid)
            visited.add(nid)

        for nid in graph:
            visit(nid)
        self.plan = {'nodes': nodes}
        self.plan_version += 1
        self.cuts = {}
        return copy.deepcopy(self.plan)

    def publish(self, snapshot, goal, revision, verify_fn, *, status, active, segments, alert=None, hold_pending=False, assistance=None, budget=None):
        age = time.time() - snapshot.get('captured_at', 0)
        fresh = 0 <= age <= 2.0 and status == 'ready' and not hold_pending
        source = {k: snapshot.get(k) for k in ('evidence_ref', 'captured_at', 'control_step')}
        source.update(revision=revision, goal_version=self.goal_version)
        facts = {}
        # Lightweight proprioceptive fact online; heavy SAM3 verification runs on explicit verify_state / finish.
        grip_norm = snapshot.get('gripper_normalized')
        grip_cmd = snapshot.get('last_gripper_command')
        empty_ok = grip_cmd == 'open' and grip_norm is not None and grip_norm >= 0.70
        facts['empty_gripper'] = dict(
            status='verified' if (fresh and empty_ok) else ('failed' if fresh else 'unknown'),
            result=dict(status='verified' if (fresh and empty_ok) else ('failed' if fresh else 'unknown'),
                        gripper_normalized=grip_norm, last_gripper_command=grip_cmd),
            source=copy.deepcopy(source),
        )
        # Goal fact reflects the latest explicit public verification (never fabricated, never simulator truth).
        last_goal_ver = snapshot.get('last_goal_verification')
        if last_goal_ver and last_goal_ver.get('control_step') == snapshot.get('last_action_step', -1):
            g = copy.deepcopy(last_goal_ver)
        else:
            g = dict(status='unknown', reason='explicit_verify_state_required_after_motion')
        facts['goal'] = dict(status=g.get('status', 'unknown'), result=g, source=copy.deepcopy(source))

        completed = set()
        for n in self.plan['nodes']:
            ident = f'{self.goal_version}:p{self.plan_version}_{n["id"]}'
            attempts = [s for s in segments.values() if s.get('task_binding', {}).get('node_id') == ident]
            if any(s.get('node_verification', {}).get('status') == 'verified' for s in attempts):
                completed.add(n['id'])

        nodes = []
        for n in self.plan['nodes']:
            name = n['skill']['name']
            args = n['skill']['arguments']
            deps = all(d in completed for d in n['depends_on'])
            ready = fresh and deps
            state = 'completed' if n['id'] in completed else 'ready' if ready else 'blocked'
            ident = f'{self.goal_version}:p{self.plan_version}_{n["id"]}'
            nodes.append(dict(
                id=ident, plan_node=n['id'], kind=name, title=n['title'], arguments=args,
                skills=[name], requires=[], requirements=[], ensures=[], effects=[],
                postconditions=[],
                depends_on=[f'{self.goal_version}:p{self.plan_version}_{d}' for d in n['depends_on']],
                status=state,
            ))

        prims = dict(enabled_primitives(self.profile))
        prims.update(TRANSACTIONAL_PRIMITIVE_SPECS)
        skills_list = [{**copy.deepcopy(v), 'name': k, 'kind': 'primitive'} for k, v in prims.items()]
        ready_nodes = [n['id'] for n in nodes if n['status'] == 'ready']
        phase = 'running' if active else ('ready' if ready_nodes else ('verified' if g.get('status') == 'verified' else 'planning'))
        state_id = _digest(dict(ep=self.episode_id, rev=revision, gv=self.goal_version, pv=self.plan_version,
                                nodes=[(n['id'], n['status']) for n in nodes], step=snapshot.get('control_step')))
        limits = (budget or {}).get('limits', {})
        used = (budget or {}).get('used', {})
        resources = dict(remaining={k: max(0, v - used.get(k, 0)) for k, v in limits.items()})
        result = dict(
            contract_version=2,
            state_id=state_id,
            episode_id=self.episode_id,
            goal_version=self.goal_version,
            revision=revision,
            description=libero_system_description(self.profile, snapshot.get('task_metadata')),
            world=dict(fresh=fresh, age_seconds=age, source=source, facts=facts,
                       localized_objects=copy.deepcopy(snapshot.get('localized_objects', {})),
                       spatial_relations=copy.deepcopy(snapshot.get('spatial_relations', {}))),
            task=dict(goal=goal, nodes=nodes, plan_version=self.plan_version,
                      status='verified' if g.get('status') == 'verified' else 'active',
                      execution=dict(phase=phase, ready_nodes=ready_nodes)),
            skills=skills_list,
            executor=dict(active_segment=active, hold_pending=hold_pending),
            resources=resources,
        )
        self.latest = result
        self.cuts[state_id] = copy.deepcopy(result)
        while len(self.cuts) > 64:
            self.cuts.pop(next(iter(self.cuts)))
        return copy.deepcopy(result)

    def bind(self, state_id, node_id, revision):
        old = self.cuts.get(state_id)
        now = self.latest
        if not old or not now or old['revision'] != revision or old['goal_version'] != self.goal_version:
            raise ValueError('Unknown or superseded plan/evidence reference')
        node = next((n for n in now['task']['nodes'] if n['id'] == node_id), None)
        if not node:
            raise ValueError('Node is not in the current plan')
        return copy.deepcopy(node)

    def view(self, revision, status, active=None, segment=None, assistance=None, **kwargs):
        if self.latest is None:
            return None
        result = copy.deepcopy(self.latest)
        if status != 'ready' or result['revision'] != revision:
            result['world']['fresh'] = False
            result['task']['execution']['ready_nodes'] = []
            result['executor']['active_segment'] = active
            result['task']['status'] = status
            result['task']['execution']['phase'] = status
        return result


class LiberoEpisode(Episode):
    default_limits = LIBERO_LIMITS

    def __init__(self, *args, **kwargs):
        self.profile = default_libero_panda_profile()
        super().__init__(*args, **kwargs)

    def validate_goal(self, goal):
        return validate_libero_goal(goal)

    def validate_skill(self, skill):
        if not isinstance(skill, dict) or set(skill) != {'name', 'arguments'}:
            raise ValueError('Skill requires name and arguments')
        return validate_libero_skill_call(self.profile, skill['name'], skill['arguments'])

    def compile_skill(self, skill, system, snapshot):
        name, args = self.validate_skill(skill)
        kwargs = ', '.join(f'{k}={v!r}' for k, v in args.items())
        return f'{name}({kwargs})', None

    def skill_definition(self, name):
        prims = dict(enabled_primitives(self.profile))
        prims.update(TRANSACTIONAL_PRIMITIVE_SPECS)
        if name not in prims:
            raise ValueError(f'Unknown or disabled primitive {name!r}')
        spec = copy.deepcopy(prims[name])
        spec['kind'] = 'primitive'
        return spec

    def make_robot_system(self):
        return LiberoSystem(self.id, profile=self.profile)

    def evidence_goals(self):
        return [self.goal]

    def _publish_scene_change(self):
        pass

    def describe(self):
        meta = getattr(self.backend, 'task_meta', None) if self.backend is not None else None
        desc = libero_system_description(self.profile, meta)
        if self.backend is not None and hasattr(self.backend, 'capability_health'):
            desc['providers'] = self.backend.capability_health()
        return desc

    def observe(self):
        snap = super().observe()
        if self.backend is not None and getattr(self.backend, 'task_meta', None) and not snap.get('task_metadata'):
            snap['task_metadata'] = copy.deepcopy(self.backend.task_meta)
        return snap

    def submit_plan(self, request_id, revision, plan):
        if not isinstance(request_id, str) or not 1 <= len(request_id) <= 128:
            raise ValueError('Invalid request ID')
        fingerprint = _digest(dict(revision=revision, plan=plan))
        key = 'plan:' + request_id
        with self.lock:
            if key in self.requests:
                old = self.requests[key]
                if old['digest'] != fingerprint:
                    raise ValueError('Plan idempotency conflict')
                return copy.deepcopy(old['result'])
            if revision != self.revision:
                raise StaleRevision('Stale goal or scene revision')
            if self.status != 'ready' or self.active:
                raise ValueError('Busy or unavailable episode')
            accepted = self.robot_system.set_plan(plan)
            result = dict(plan_version=self.robot_system.plan_version, revision=self.revision, plan=accepted)
            self.requests[key] = dict(digest=fingerprint, result=copy.deepcopy(result))
            self.event('plan_admitted', plan_version=self.robot_system.plan_version, nodes=len(accepted['nodes']))
            self._persist()
            return result


from . import rua_geometry


class LiberoBackend:
    """Sole-owner LIBERO physics backend connected to live SAM3, GraspNet, and cuRobo HTTP providers."""

    period = 0.05

    def __init__(self, episode, evaluation=False, adapter_factory=None, sam3_url=None, graspnet_url=None, curobo_url=None):
        self.episode = episode
        self.evaluation = evaluation
        self._adapter_factory = adapter_factory
        self.sam3_url = sam3_url or os.environ.get('SAM3_URL', 'http://127.0.0.1:8114')
        self.graspnet_url = graspnet_url or os.environ.get('GRASPNET_URL', 'http://127.0.0.1:8115')
        self.curobo_url = curobo_url or os.environ.get('CUROBO_URL', 'http://127.0.0.1:8118')
        self.owner = None
        self.adapter = None
        self.tick = 0
        self.last_png_tick = -100
        self.last_action_tick = 0
        self.encoder = np.zeros(7, dtype=np.float64)
        self.latest_obs = None
        self.task_meta = {}
        self.objects = {}          # public SAM3-localized instances: key -> dict(geom, mask, camera, ...)
        self.baselines = {}        # first-seen public 3D centers for moved / placement anti-FP checks
        self.held_hint = None
        self.last_grasped_target = None
        self.active_grasp_offset_xy = [0.0, 0.0]
        self.active_grasp_quat_wxyz = [0.0, 1.0, 0.0, 0.0]
        self.failed_grasp_keys = set()
        self.rua_level = {"r1": 1, "r2": 2, "r3": 3}.get(os.environ.get("RUA_TRIAL"), 0)
        self.retired_contacts = []
        self.last_release = None
        self.grasp_depth = None
        self.container_placements = {}
        self.last_goal_verification = None
        self.record_dataset = False
        self.dataset_img_size = 128
        self.preferred_grasp_rim = None
        self.skill_library = None
        self.attempted_learned_skills = []
        self._traj_buf = []
        self._last_rec_q = None
        self._last_rec_grip = None
        self.closing = False
        self._obs_lock = threading.RLock()

    def _ensure_libero_config(self):
        cfg_dir = Path.home() / '.libero'
        cfg_dir.mkdir(exist_ok=True)
        cfg_file = cfg_dir / 'config.yaml'
        if not cfg_file.exists():
            repo_root = Path(__file__).resolve().parents[2]
            libero_root = repo_root / 'third_party' / 'libero-pro' / 'libero' / 'libero'
            cfg_file.write_text(
                f"benchmark_root: {libero_root}\n"
                f"bddl_files: {libero_root / 'bddl_files'}\n"
                f"init_states: {libero_root / 'init_files'}\n"
                f"datasets: {libero_root.parent / 'datasets'}\n"
                f"assets: {libero_root / 'assets'}\n",
                encoding='utf-8',
            )

    def initialize(self):
        self.owner = threading.get_ident()
        payload = (self.episode.creation or {}).get('payload', {})
        suite = payload.get('suite', 'libero_spatial')
        task_id = int(payload.get('task_id', 0))
        init_mode = payload.get('init_mode', 'saved')
        self.record_dataset = bool(payload.get('record_dataset', os.environ.get('LIBERO_RECORD_DATASET', '0') == '1'))
        self.dataset_img_size = int(payload.get('dataset_img_size', os.environ.get('LIBERO_DATASET_IMG_SIZE', '128')))
        self.preferred_grasp_rim = payload.get('preferred_grasp_rim') or os.environ.get('LIBERO_GRASP_RIM') or None
        skill_lib_path = payload.get('skill_library') or os.environ.get('LIBERO_SKILL_LIBRARY') or None
        if skill_lib_path:
            from .skill_library import SkillLibrary
            key = str(Path(skill_lib_path).resolve())
            if key not in _SKILL_LIB_CACHE:
                _SKILL_LIB_CACHE[key] = SkillLibrary(key)
            self.skill_library = _SKILL_LIB_CACHE[key]
        task_ref = f'{suite}:{task_id}'

        v2s_scene = payload.get('video2sim_scene') or os.environ.get('LIBERO_V2S_SCENE') or None
        if suite == 'scene_factory':
            v2s_scene = os.environ.get('LIBERO_FACTORY_SCENE')
            if not v2s_scene:
                raise ValueError('LIBERO_FACTORY_SCENE is required for scene_factory')
        if self._adapter_factory is not None:
            self.adapter = self._adapter_factory(suite=suite, task_id=task_id, init_mode=init_mode)
        elif suite == 'video2sim' or v2s_scene:
            from .video2sim_env import make_video2sim_adapter
            self.adapter = make_video2sim_adapter(
                v2s_scene,
                camera_height=int(payload.get('camera_height', os.environ.get('LIBERO_CAM_HEIGHT', '480'))),
                camera_width=int(payload.get('camera_width', os.environ.get('LIBERO_CAM_WIDTH', '640'))),
                horizon=20000,
            )
        else:
            self._ensure_libero_config()
            from cap_harness.libero.adapter import LiberoAdapter
            self.adapter = LiberoAdapter(
                camera_height=int(payload.get('camera_height', os.environ.get('LIBERO_CAM_HEIGHT', '480'))),
                camera_width=int(payload.get('camera_width', os.environ.get('LIBERO_CAM_WIDTH', '640'))),
                horizon=20000,
                init_mode=init_mode,
            )

        seed = int(self.episode.seed) if self.episode.seed > 0 else 1
        if suite == 'scene_factory' and self._adapter_factory is None:
            if (self.adapter.registry.spec.get('schema') != 'scene_factory.v1'
                    or self.adapter.registry.spec.get('seed') != seed):
                raise ValueError('scene_factory manifest schema or seed does not match the episode')
        obs = self.adapter.reset(task_ref, seed=seed)
        with self._obs_lock:
            self.latest_obs = obs
        self.encoder = np.asarray(obs.robot_state.joint_positions['primary'], dtype=np.float64).copy()
        meta = self.adapter.task_metadata
        self.task_meta = dict(
            suite=meta.suite_name,
            task_id=int(meta.task_id),
            task_name=meta.task_name,
            task_ref=meta.task_ref,
            language=meta.language,
            init_mode=init_mode,
            seed=seed,
        )
        self.episode.event('libero_task_initialized', **self.task_meta)

    def joints(self):
        assert threading.get_ident() == self.owner
        return self.encoder.tolist()

    def step(self, target, gripper):
        assert threading.get_ident() == self.owner
        from cap_harness.contracts import ArmCommand, RobotAction
        # Record pre-action observation + commanded action strictly during active motion (strips dead LLM/planning pauses!)
        if self.record_dataset and getattr(self.episode, 'motion', False) and self.latest_obs is not None:
            obs_pre = self.latest_obs
            st_pre = obs_pre.robot_state
            q_now = np.asarray(st_pre.joint_positions['primary'], dtype=np.float32)
            grip_now = float(st_pre.gripper_positions['primary'])
            moved = (
                self._last_rec_q is None
                or float(np.max(np.abs(q_now - self._last_rec_q))) > 1.5e-4
                or abs(grip_now - (self._last_rec_grip or 0.0)) > 2.0e-3
            )
            if moved or self.task_meta.get('suite') == 'scene_factory':
                sz = self.dataset_img_size
                ov_rgb = np.asarray(
                    Image.fromarray(np.asarray(obs_pre.cameras['agentview'].rgb, dtype=np.uint8)).resize((sz, sz), Image.Resampling.BILINEAR),
                    dtype=np.uint8,
                )
                if 'robot0_eye_in_hand' in obs_pre.cameras:
                    wr_rgb = np.asarray(
                        Image.fromarray(np.asarray(obs_pre.cameras['robot0_eye_in_hand'].rgb, dtype=np.uint8)).resize((sz, sz), Image.Resampling.BILINEAR),
                        dtype=np.uint8,
                    )
                else:
                    wr_rgb = np.zeros_like(ov_rgb)
                pose_pre = st_pre.end_effector_poses['primary']
                self._traj_buf.append(dict(
                    agentview_rgb=ov_rgb,
                    wrist_rgb=wr_rgb,
                    qpos=q_now.copy(),
                    tcp_xyz=np.asarray(pose_pre.position, dtype=np.float32),
                    tcp_wxyz=np.asarray(pose_pre.quaternion_wxyz, dtype=np.float32),
                    gripper_pos=np.array([grip_now], dtype=np.float32),
                    action_qpos=np.asarray(target, dtype=np.float32),
                    action_gripper=np.array([float(gripper)], dtype=np.float32),
                    tick=int(self.tick),
                    sim_time=float(self.sim_time()),
                ))
                self._last_rec_q = q_now.copy()
                self._last_rec_grip = grip_now

        action = RobotAction(
            arms={
                'primary': ArmCommand(
                    mode='joint_position',
                    target=np.asarray(target, dtype=np.float64),
                    gripper_position=float(gripper),
                    embodiment=self.adapter.embodiment,
                )
            }
        )
        res = self.adapter.step(action)
        if self.record_dataset and self.task_meta.get('suite') == 'scene_factory' and self._traj_buf:
            row = self._traj_buf[-1]
            if row['tick'] == self.tick:
                if res.observation is None:
                    self._traj_buf.pop()
                else:
                    after = res.observation.robot_state.end_effector_poses['primary']
                    row['delta_eef_xyz'] = np.asarray(after.position, dtype=np.float32) - row['tcp_xyz']
        if res.observation is not None:
            with self._obs_lock:
                self.latest_obs = res.observation
            self.encoder = np.asarray(res.observation.robot_state.joint_positions['primary'], dtype=np.float64).copy()
        self.tick += 1

    def _flush_recorded_trajectory(self):
        """Write pause-free 20Hz active-motion trajectory to episode_dir/demo_trajectory.h5."""
        if not self.record_dataset or not self._traj_buf:
            return None
        import h5py
        out_path = self.episode.directory / 'demo_trajectory.h5'
        buf = self._traj_buf
        with h5py.File(out_path, 'w') as hf:
            obs_g = hf.create_group('obs')
            obs_g.create_dataset('agentview_rgb', data=np.stack([r['agentview_rgb'] for r in buf]), compression='gzip', compression_opts=4)
            obs_g.create_dataset('wrist_rgb', data=np.stack([r['wrist_rgb'] for r in buf]), compression='gzip', compression_opts=4)
            obs_g.create_dataset('qpos', data=np.stack([r['qpos'] for r in buf]))
            obs_g.create_dataset('tcp_xyz', data=np.stack([r['tcp_xyz'] for r in buf]))
            obs_g.create_dataset('tcp_wxyz', data=np.stack([r['tcp_wxyz'] for r in buf]))
            obs_g.create_dataset('gripper_pos', data=np.stack([r['gripper_pos'] for r in buf]))
            actions = np.concatenate([np.stack([r['action_qpos'] for r in buf]), np.stack([r['action_gripper'] for r in buf])], axis=1)
            hf.create_dataset('actions', data=actions.astype(np.float32))
            if self.task_meta.get('suite') == 'scene_factory':
                hf.create_dataset('delta_eef_xyz', data=np.stack([r['delta_eef_xyz'] for r in buf]))
                hf.attrs['delta_eef_xyz_frame'] = 'world'
                hf.attrs['delta_eef_xyz_units'] = 'm'
                hf.attrs['scene_name'] = self.task_meta['task_name']
            hf.create_dataset('ticks', data=np.array([r['tick'] for r in buf], dtype=np.int32))
            hf.create_dataset('sim_times', data=np.array([r['sim_time'] for r in buf], dtype=np.float32))
            hf.attrs['suite'] = str(self.task_meta.get('suite', ''))
            hf.attrs['task_id'] = int(self.task_meta.get('task_id', -1))
            hf.attrs['seed'] = int(self.task_meta.get('seed', -1))
            hf.attrs['language'] = str(self.task_meta.get('language', ''))
            hf.attrs['num_steps'] = len(buf)
            hf.attrs['active_motion_only'] = True
            hf.attrs['preferred_grasp_rim'] = str(self.preferred_grasp_rim or '')
        self._traj_buf = []
        return out_path

    def sim_time(self):
        return float(self.adapter.current_time_s) if self.adapter is not None else 0.0

    def capture(self):
        assert threading.get_ident() == self.owner
        with self._obs_lock:
            obs = self.latest_obs
        if obs is None:
            obs = self.adapter.get_observation()
            with self._obs_lock:
                self.latest_obs = obs

        overview_ref = f'frame-{self.tick:06d}.png'
        wrist_ref = f'view-robot0_eye_in_hand-{self.tick:06d}.png'
        if self.tick == 0 or (self.tick - self.last_png_tick >= 10) or not (self.episode.directory / overview_ref).exists():
            Image.fromarray(np.asarray(obs.cameras['agentview'].rgb, dtype=np.uint8)).save(self.episode.directory / overview_ref)
            if 'robot0_eye_in_hand' in obs.cameras:
                Image.fromarray(np.asarray(obs.cameras['robot0_eye_in_hand'].rgb, dtype=np.uint8)).save(self.episode.directory / wrist_ref)
            self.last_png_tick = self.tick
        else:
            overview_ref = f'frame-{self.last_png_tick:06d}.png'
            wrist_ref = f'view-robot0_eye_in_hand-{self.last_png_tick:06d}.png'

        if self.evaluation and (self.tick == 0 or self.tick % 20 == 0):
            self._private_score()

        st = obs.robot_state
        pose = st.end_effector_poses['primary']
        grip_norm = float(st.gripper_positions['primary'])
        cmd_str = 'open' if self.episode.gripper > 0.5 else 'closed'

        with self._obs_lock:
            loc_summary = {
                k: {
                    'position_xyz': v['position_xyz'],
                    'bbox_min_xyz': v['bbox_min_xyz'],
                    'bbox_max_xyz': v['bbox_max_xyz'],
                    'extent_xyz': v['extent_xyz'],
                    'uv_center': v.get('uv_center'),
                    'score': v.get('score'),
                    'camera': v.get('camera'),
                }
                for k, v in self.objects.items()
            }
            last_ver = copy.deepcopy(self.last_goal_verification)

        return dict(
            captured_at=time.time(),
            control_step=self.tick,
            last_action_step=self.last_action_tick,
            simulation_time=self.sim_time(),
            evidence_ref=overview_ref,
            image_ref=overview_ref,
            wrist_image_ref=wrist_ref,
            joint_positions=np.asarray(st.joint_positions['primary'], dtype=np.float64).tolist(),
            tcp_xyz=np.asarray(pose.position, dtype=np.float64).tolist(),
            tcp_wxyz=np.asarray(pose.quaternion_wxyz, dtype=np.float64).tolist(),
            gripper_normalized=grip_norm,
            gripper_width_m=round(grip_norm * 0.08, 5),
            last_gripper_command=cmd_str,
            task_metadata=copy.deepcopy(self.task_meta),
            localized_objects=loc_summary,
            spatial_relations=compute_spatial_relations(loc_summary),
            last_goal_verification=last_ver,
            available_learned_skills=(
                self.skill_library.match(self.task_meta.get('language', ''), suite=self.task_meta.get('suite'))
                if self.skill_library is not None else []
            ),
            attempted_learned_skills=list(self.attempted_learned_skills),
        )

    def _private_score(self):
        """Strictly offline ground-truth logger. Never read by perception, planning, or S2."""
        if self.adapter is None:
            return
        try:
            success = bool(self.adapter.check_success())
            reward = self.adapter.compute_reward()
            with self._obs_lock:
                obs = self.latest_obs
            tcp = np.asarray(obs.robot_state.end_effector_poses['primary'].position, dtype=float).tolist() if obs else None
            grip = float(obs.robot_state.gripper_positions['primary']) if obs else None
            row = dict(
                control_step=self.tick,
                simulation_time=self.sim_time(),
                suite=self.task_meta.get('suite'),
                task_id=self.task_meta.get('task_id'),
                task_ref=self.task_meta.get('task_ref'),
                seed=self.task_meta.get('seed'),
                check_success=success,
                reward=float(reward) if reward is not None else None,
                tcp_xyz=tcp,
                gripper_normalized=grip,
                gripper_command=float(self.episode.gripper),
            )
            if self.task_meta.get('suite') == 'scene_factory':
                from .scene_factory.physics_gate import check_success
                row['placement'] = {}
                check_success(self.adapter._env.env, row['placement'])
            with (self.episode.directory / 'evaluation-private.jsonl').open('a', encoding='utf-8') as f:
                f.write(json.dumps(row) + '\n')
        except Exception:
            pass

    def capability_health(self):
        return dict(sam3_url=self.sam3_url, graspnet_url=self.graspnet_url, curobo_url=self.curobo_url)

    def _get_camera(self, camera_alias=None):
        with self._obs_lock:
            obs = self.latest_obs
        if obs is None:
            raise ValueError('No camera observation available yet')
        cam_key = 'robot0_eye_in_hand' if camera_alias in {'wrist', 'robot0_eye_in_hand'} else 'agentview'
        if cam_key not in obs.cameras:
            cam_key = 'agentview'
        return cam_key, obs.cameras[cam_key]

    def _segment_instances(self, query, camera_alias='overview', pixel_uv=None):
        """Run public SAM3 segmentation and measure 3D geometry for all distinct instances."""
        from cap_harness.providers.sam3.client import Sam3Provider
        MIN_SAM3_SCORE = 0.10
        cam_key, cam = self._get_camera(camera_alias)
        provider = Sam3Provider(self.sam3_url, timeout_s=30, max_retries=0)
        if pixel_uv is not None:
            res = provider.segment_point(cam, np.array([[float(pixel_uv[0]), float(pixel_uv[1])]], dtype=np.float64))
        else:
            res = provider.segment_text(cam, query)
        if not res.ok or not res.segmentations:
            self._last_sam3_top_score = 0.0
            return cam_key, cam, []

        top_score = max(float(s.score) for s in res.segmentations)
        self._last_sam3_top_score = top_score
        # Reject near-zero confidence hallucinations (e.g. rare words like "ramekin" scoring 0.0002)
        if pixel_uv is None and top_score < MIN_SAM3_SCORE:
            return cam_key, cam, []
        min_score = max(MIN_SAM3_SCORE, top_score * 0.25) if pixel_uv is None else 0.0
        kept = []
        for s in res.segmentations:
            if float(s.score) < min_score and (pixel_uv is None or len(kept) >= 1):
                continue
            mask = np.asarray(s.mask, dtype=bool)
            if any(_mask_iou(mask, prev['mask']) > 0.55 for prev in kept):
                continue
            geom = _measure_mask_geometry(cam, mask)
            if geom.get('status') != 'available':
                continue
            if self.rua_level:
                geom['axis_quat'] = rua_geometry.footprint(_project_cam(cam, mask)[1])
            geom['score'] = round(float(s.score), 4)
            geom['camera'] = cam_key
            geom['mask'] = mask
            kept.append(geom)
            if len(kept) >= 8:
                break
        # Prune composite-union masks (zero GT): if mask A covers >=65% of two or more smaller masks B, C
        # from the same query (e.g. SAM3 merging two adjacent drawer handles), drop the composite union A!
        if len(kept) >= 3:
            pruned = []
            for i, gi in enumerate(kept):
                mi = gi['mask']
                ai = int(mi.sum())
                covered_children = 0
                for j, gj in enumerate(kept):
                    if i == j:
                        continue
                    mj = gj['mask']
                    aj = int(mj.sum())
                    if aj >= ai * 0.85:
                        continue
                    inter = int(np.logical_and(mi, mj).sum())
                    if aj > 0 and (inter / aj) >= 0.65:
                        covered_children += 1
                if covered_children >= 2:
                    continue
                pruned.append(gi)
            if pruned:
                kept = pruned
        return cam_key, cam, kept[:6]

    def _plan_pose(self, segment, xyz, quat_wxyz, exclude=None, held_bounds_xyz=None, contact_corridor=None, corridor_radius=0.095, z_min=-0.025, z_max=0.70):
        from cap_harness.contracts import PlanningScene, PointCloud, Pose
        from cap_harness.providers.curobo.client import CuRoboProvider
        self.episode.checkpoint(segment)
        _, cam = self._get_camera('overview')
        mask_exclude = None
        excludes = [exclude] if isinstance(exclude, str) else list(exclude or [])
        if excludes:
            with self._obs_lock:
                for ex_name in excludes:
                    entry = self.objects.get(ex_name)
                    if entry is not None and entry.get('mask') is not None and entry.get('camera') == 'agentview':
                        m = np.asarray(entry['mask'], dtype=bool)
                        mask_exclude = m if mask_exclude is None else np.logical_or(mask_exclude, m)

        if mask_exclude is not None:
            _, points = _project_cam(cam, ~mask_exclude)
        else:
            _, points = _project_cam(cam)

        # Keep relevant tabletop/workspace region above floor/table-underside
        if len(points):
            points = points[(points[:, 2] > float(z_min)) & (points[:, 2] < float(z_max))]

        if contact_corridor is not None and len(points):
            a_pt = np.asarray(contact_corridor[0], dtype=np.float64)
            b_pt = np.asarray(contact_corridor[1], dtype=np.float64)
            ab = b_pt[:2] - a_pt[:2]
            ab2 = float(np.dot(ab, ab))
            if ab2 > 1e-8:
                t_proj = np.clip(((points[:, :2] - a_pt[:2]) @ ab) / ab2, 0.0, 1.0)
                closest = a_pt[:2] + t_proj[:, None] * ab[None, :]
                dist_xy = np.linalg.norm(points[:, :2] - closest, axis=1)
            else:
                dist_xy = np.linalg.norm(points[:, :2] - a_pt[:2], axis=1)
            z_lo = max(-0.025, float(min(a_pt[2], b_pt[2])) - 0.06)
            z_hi = float(max(a_pt[2], b_pt[2])) + 0.20
            in_corridor = (dist_xy < float(corridor_radius)) & (points[:, 2] > z_lo) & (points[:, 2] < z_hi)
            points = points[~in_corridor]

        if len(points) == 0:
            points = np.array([[2.0, 2.0, 2.0]], dtype=np.float64)
        elif len(points) > 12000:
            points = points[::max(1, len(points) // 12000)]

        voxel_size = 0.015
        if held_bounds_xyz is not None:
            margin = min(0.035, max(0.0, float(max(held_bounds_xyz)) * 0.35))
            voxel_size = max(0.015, min(0.04, 0.015 + margin))

        with self._obs_lock:
            obs = self.latest_obs
        state = obs.robot_state
        context = self.adapter.get_planning_context()
        provider = CuRoboProvider(self.curobo_url, timeout_s=60, max_retries=0, control_period_s=self.period)
        pose = Pose(np.asarray(xyz, dtype=np.float64), np.asarray(quat_wxyz, dtype=np.float64), 'robot_base')
        self.episode.event(
            'motion_plan_requested',
            target_xyz=[float(v) for v in xyz],
            target_wxyz=[float(v) for v in quat_wxyz],
            scene_points=int(len(points)),
            voxel_size_m=voxel_size,
        )
        result = provider.plan_to_pose(
            state,
            pose,
            scene=PlanningScene(PointCloud(points, 'robot_base'), voxel_size_m=voxel_size),
            context=context,
        )
        self.episode.checkpoint(segment)
        if not result.ok or result.trajectory is None:
            raise ValueError(f'cuRobo motion plan failed: {result.error}')
        return result.trajectory

    def _move_trajectory(self, segment, trajectory):
        e = self.episode
        with e.cv:
            e.checkpoint(segment)
            expected = np.asarray(trajectory.expected_start.joint_positions['primary'], dtype=np.float64)
            if float(np.max(np.abs(self.encoder - expected))) > 0.08:
                raise ValueError('Trajectory start no longer matches encoders')
        # Faithful waypoint tracking: wait up to 7 physics ticks per waypoint until within 0.04 rad
        # so velocity clamping (0.05 rad/step) never causes chord/corner-cutting into cabinet/table obstacles!
        for waypoint in trajectory.joint_positions:
            wp_arr = np.asarray(waypoint, dtype=np.float64)
            with e.cv:
                e.checkpoint(segment)
                e.target = wp_arr.tolist()
                e.motion = True
                wp_end = self.tick + 7
                while self.tick < wp_end:
                    tick = self.tick
                    while self.tick <= tick:
                        e.checkpoint(segment)
                        e.cv.wait(0.02)
                    if float(np.max(np.abs(self.encoder - wp_arr))) <= 0.04:
                        break
        end = self.tick + 95
        final_wp = np.asarray(trajectory.joint_positions[-1], dtype=np.float64)
        with e.cv:
            while float(np.max(np.abs(self.encoder - final_wp))) > 0.012:
                e.checkpoint(segment)
                if self.tick >= end:
                    break
                e.cv.wait(0.03)
            e.motion = False
            self.last_action_tick = self.tick
            self.last_goal_verification = None
            # Wait for at least one fresh post-settle physics capture so observe() never returns mid-motion TCP
            settle_tick = self.tick
            while self.tick < settle_tick + 5:
                e.checkpoint(segment)
                e.cv.wait(0.03)
        return dict(status='verified', scope='trajectory_tracking_only')

    def verify(self, goal, snapshot):
        """3-valued public verifier (verified / failed / unknown) using fresh SAM3 RGB-D + proprioception.

        Never reads simulator ground truth or check_success().
        """
        goal = validate_libero_goal(goal)
        results = []
        for cond in goal['all']:
            pred = cond['predicate']
            if pred == 'empty_gripper':
                grip_norm = snapshot.get('gripper_normalized')
                cmd = snapshot.get('last_gripper_command')
                if grip_norm is None:
                    results.append(dict(condition=cond, status='unknown', reason='gripper_proprioception_unavailable'))
                elif cmd == 'open' and grip_norm >= 0.70:
                    results.append(dict(condition=cond, status='verified', reason='public_gripper_open', gripper_normalized=grip_norm))
                else:
                    results.append(dict(condition=cond, status='failed', reason='gripper_not_open', gripper_normalized=grip_norm, command=cmd))
            elif pred == 'holding':
                obj = cond['object']
                grip_norm = snapshot.get('gripper_normalized')
                cmd = snapshot.get('last_gripper_command')
                tcp = snapshot.get('tcp_xyz') or [0.0, 0.0, 0.0]
                if cmd != 'closed' or (grip_norm is not None and grip_norm >= 0.96):
                    results.append(dict(condition=cond, status='failed', reason='gripper_is_open', gripper_normalized=grip_norm))
                    continue
                with self._obs_lock:
                    prior = self.objects.get(obj) or self.objects.get(_base_query(obj))
                if tcp[2] < 0.08:
                    results.append(dict(condition=cond, status='unknown', reason='lift_above_surface_required_for_custody_check', tcp_z=tcp[2]))
                    continue
                if grip_norm is not None and grip_norm > 0.065:
                    results.append(dict(condition=cond, status='verified', reason='proprioceptive_jaw_width_and_lift_confirmed',
                                        gripper_normalized=grip_norm, tcp_z=tcp[2]))
                    continue
                # For thin-walled objects (e.g. bowl rims where jaw width is ~0.042 vs empty 0.039),
                # confirm via fresh SAM3 RGB-D that the 3D pre-grasp resting spot is now clear!
                if prior is not None:
                    prior_xyz = np.asarray(prior['position_xyz'], dtype=np.float64)
                    _, _, fresh_insts = self._segment_instances(_base_query(obj), 'overview')
                    still_there = any(
                        float(np.linalg.norm(np.asarray(i['position_xyz'][:2]) - prior_xyz[:2])) < 0.040
                        and abs(float(i['position_xyz'][2]) - float(prior_xyz[2])) < 0.035
                        for i in fresh_insts
                    )
                    if self.rua_level >= 2 and not still_there:
                        reason = rua_geometry.unresolved_hold(grip_norm, prior_xyz, fresh_insts, tcp)
                        if reason:
                            results.append(dict(condition=cond, status='unknown', reason=reason))
                            continue
                    if not still_there:
                        results.append(dict(condition=cond, status='verified', reason='visual_lift_cleared_pre_grasp_spot',
                                            gripper_normalized=grip_norm, tcp_z=tcp[2]))
                    else:
                        results.append(dict(condition=cond, status='failed', reason='object_still_at_pre_grasp_location',
                                            gripper_normalized=grip_norm, prior_xyz=prior_xyz.tolist()))
                else:
                    results.append(dict(condition=cond, status='unknown', reason='no_pre_grasp_reference_for_thin_object'))
            elif pred in ('on', 'inside'):
                obj = cond['object']
                sup = cond['support'] if pred == 'on' else cond['container']
                grip_norm = snapshot.get('gripper_normalized')
                cmd = snapshot.get('last_gripper_command')
                if cmd != 'open' or (grip_norm is not None and grip_norm < 0.70):
                    results.append(dict(condition=cond, status='unknown', reason='placement_requires_release_evidence',
                                        gripper_normalized=grip_norm, command=cmd))
                    continue
                _, _, obj_insts = self._segment_instances(_base_query(obj), 'overview')
                if _base_query(sup) == 'opened_drawer_cavity':
                    with self._obs_lock:
                        cached_cav = self.objects.get(sup) or self.objects.get('opened_drawer_cavity')
                    sup_insts = [cached_cav] if cached_cav is not None else []
                else:
                    _, _, sup_insts = self._segment_instances(_base_query(sup), 'overview')
                if not sup_insts:
                    # Fallback to previously cached static support/container if currently partially occluded
                    with self._obs_lock:
                        cached_sup = self.objects.get(sup) or self.objects.get(_base_query(sup))
                    if cached_sup is not None:
                        sup_insts = [cached_sup]
                if self.rua_level >= 2 and pred == 'inside' and not obj_insts and sup_insts:
                    try:
                        _, _, obj_insts = self._segment_instances(_base_query(obj), 'wrist')
                    except (ValueError, RuntimeError):
                        obj_insts = []
                if not obj_insts or not sup_insts:
                    results.append(dict(condition=cond, status='unknown', reason='fresh_segmentation_unavailable',
                                        object_detections=len(obj_insts), support_detections=len(sup_insts)))
                    continue
                # Pick support/container instance closest to cached support if known, else top-scored
                with self._obs_lock:
                    cached_sup = self.objects.get(sup) or self.objects.get(_base_query(sup))
                    prior_obj = self.baselines.get(obj) or self.baselines.get(_base_query(obj))
                if cached_sup is not None:
                    sc = np.asarray(cached_sup['position_xyz'][:2])
                    sup_g = min(sup_insts, key=lambda x: float(np.linalg.norm(np.asarray(x['position_xyz'][:2]) - sc)))
                else:
                    sup_g = sup_insts[0]
                sup_lo = np.asarray(sup_g['bbox_min_xyz'], dtype=np.float64)
                sup_hi = np.asarray(sup_g['bbox_max_xyz'], dtype=np.float64)
                sup_center = (sup_lo + sup_hi) / 2.0
                sup_radius = float(max(sup_hi[0] - sup_lo[0], sup_hi[1] - sup_lo[1]) / 2.0)
                xy_tol = max(0.065, sup_radius + 0.015) if pred == 'inside' else max(0.060, sup_radius)

                best_dist = 999.0
                matched = None

                def _match_instances(cand_insts):
                    nonlocal best_dist
                    for inst in cand_insts:
                        olo = np.asarray(inst['bbox_min_xyz'], dtype=np.float64)
                        ohi = np.asarray(inst['bbox_max_xyz'], dtype=np.float64)
                        oc = (olo + ohi) / 2.0
                        xy_d = float(np.linalg.norm(oc[:2] - sup_center[:2]))
                        if xy_d < best_dist:
                            best_dist = xy_d
                        if self.rua_level >= 2:
                            # A partially visible object must not certify its own support.
                            if np.linalg.norm(oc - sup_center) < .012 and np.linalg.norm((ohi-olo)-(sup_hi-sup_lo)) < .022:
                                continue
                            if pred == 'inside' and (np.any(oc[:2] < sup_lo[:2]) or np.any(oc[:2] > sup_hi[:2])
                                                    or ohi[2] > sup_hi[2]+.012):
                                continue
                            if pred == 'on' and xy_d > max(.028, sup_radius * .60):
                                continue
                        if pred == 'inside':
                            in_xy = bool(
                                (sup_lo[0] - 0.035 <= oc[0] <= sup_hi[0] + 0.035)
                                and (sup_lo[1] - 0.035 <= oc[1] <= sup_hi[1] + 0.035)
                            )
                            z_ok = (olo[2] <= sup_hi[2] + 0.075) and (ohi[2] >= sup_lo[2] - 0.020)
                            if (in_xy or xy_d <= xy_tol) and z_ok:
                                return (inst, xy_d, float(olo[2] - sup_hi[2]))
                        else:
                            z_ok = (olo[2] <= sup_hi[2] + 0.060) and (ohi[2] >= sup_lo[2] - 0.015)
                            if xy_d <= xy_tol and z_ok:
                                return (inst, xy_d, float(olo[2] - sup_hi[2]))
                    return None

                matched = _match_instances(obj_insts)
                # Active multi-view check for tall opaque containers (e.g. wicker basket blocking side overview):
                # look straight down via wrist camera (robot0_eye_in_hand) if overview missed the object inside!
                if matched is None and pred == 'inside':
                    try:
                        _, _, wrist_insts = self._segment_instances(_base_query(obj), 'wrist')
                        if wrist_insts:
                            matched = _match_instances(wrist_insts)
                            if matched is not None:
                                obj_insts = list(obj_insts) + list(wrist_insts)
                    except Exception:
                        pass
                if matched is not None:
                    inst, xy_d, z_gap = matched
                    # Anti-false-positive check: if target object started far from support/container, ensure
                    # its original 3D resting spot was actually cleared (prevents confusing two identical instances!).
                    if prior_obj is not None:
                        p_xyz = np.asarray(prior_obj, dtype=np.float64)
                        if float(np.linalg.norm(p_xyz[:2] - sup_center[:2])) > 0.08:
                            still_at_origin = any(
                                float(np.linalg.norm(np.asarray(x['position_xyz'][:2]) - p_xyz[:2])) < 0.035
                                and abs(float(x['position_xyz'][2]) - float(p_xyz[2])) < 0.035
                                for x in obj_insts
                            )
                            if still_at_origin:
                                results.append(dict(
                                    condition=cond, status='failed',
                                    reason='target_object_still_at_original_location_wrong_instance_on_support',
                                    original_xyz=p_xyz.tolist(), support_center_xyz=sup_center.tolist(),
                                ))
                                continue
                    results.append(dict(
                        condition=cond, status='verified',
                        reason='public_rgbd_object_inside_container' if pred == 'inside' else 'public_rgbd_object_on_support',
                        xy_distance_m=round(xy_d, 4), z_gap_m=round(z_gap, 4),
                        object_center_xyz=inst['position_xyz'], support_center_xyz=sup_center.tolist(),
                    ))
                else:
                    results.append(dict(
                        condition=cond, status='failed',
                        reason='object_not_inside_container' if pred == 'inside' else 'object_not_on_support',
                        closest_xy_distance_m=round(best_dist, 4), xy_tolerance_m=round(xy_tol, 4),
                        detected_object_centers=[i['position_xyz'] for i in obj_insts],
                        support_center_xyz=sup_center.tolist(),
                    ))
            elif pred == 'moved':
                obj = cond['object']
                min_d = float(cond.get('min_distance_m', 0.03))
                with self._obs_lock:
                    base = self.baselines.get(obj) or self.baselines.get(_base_query(obj))
                if base is None:
                    results.append(dict(condition=cond, status='unknown', reason='no_initial_baseline_localized'))
                    continue
                _, _, insts = self._segment_instances(_base_query(obj), 'overview')
                if not insts:
                    results.append(dict(condition=cond, status='unknown', reason='fresh_segmentation_unavailable'))
                    continue
                b_xyz = np.asarray(base, dtype=np.float64)
                min_dist_to_base = min(float(np.linalg.norm(np.asarray(i['position_xyz'], dtype=np.float64) - b_xyz)) for i in insts)
                if min_dist_to_base >= min_d:
                    results.append(dict(condition=cond, status='verified', reason='public_rgbd_object_moved',
                                        displacement_3d_m=round(min_dist_to_base, 4), threshold_m=min_d))
                else:
                    results.append(dict(condition=cond, status='failed', reason='object_displacement_below_threshold',
                                        displacement_3d_m=round(min_dist_to_base, 4), threshold_m=min_d))

        status = (
            'failed' if any(r['status'] == 'failed' for r in results)
            else 'unknown' if any(r['status'] == 'unknown' for r in results)
            else 'verified'
        )
        verdict = dict(
            status=status,
            conditions=results,
            control_step=self.last_action_tick,
            verified_at=time.time(),
            scope='public_rgbd_and_proprioception_only',
        )
        with self._obs_lock:
            self.last_goal_verification = copy.deepcopy(verdict)
        return verdict

    def _resolve_object_entry(self, target):
        with self._obs_lock:
            entry = self.objects.get(target)
        if entry is not None:
            return entry
        _, _, insts = self._segment_instances(_base_query(target), 'overview')
        if not insts:
            return None
        idx = 0
        if '#' in target:
            try:
                idx = int(target.split('#', 1)[1])
            except ValueError:
                idx = 0
        entry = insts[min(idx, len(insts) - 1)]
        with self._obs_lock:
            self.objects[target] = entry
            self.baselines.setdefault(target, list(entry['position_xyz']))
        return entry

    def _drive_gripper(self, segment, target_grip, target_name=None, grasp_quat=None):
        e = self.episode
        with e.cv:
            e.checkpoint(segment)
            e.gripper = float(target_grip)
            e.motion = True
            start = self.tick
            while self.tick - start < 30:
                e.checkpoint(segment)
                e.cv.wait(0.03)
            e.motion = False
            self.last_action_tick = self.tick
            self.last_goal_verification = None
        if target_grip > 0.5:
            self.held_hint = None
            self.active_grasp_offset_xy = [0.0, 0.0]
            self.active_grasp_quat_wxyz = [0.0, 1.0, 0.0, 0.0]
        else:
            self.held_hint = target_name or 'grasped_object'
            if target_name:
                self.last_grasped_target = target_name
            snap_now = e.observe()
            tcp_xy = np.asarray((snap_now.get('tcp_xyz') or [0.0, 0.0, 0.0])[:2], dtype=np.float64)
            tcp_q = snap_now.get('tcp_wxyz')
            if grasp_quat is not None:
                self.active_grasp_quat_wxyz = [round(float(v), 5) for v in grasp_quat]
            elif tcp_q is not None:
                self.active_grasp_quat_wxyz = [round(float(v), 5) for v in tcp_q]
            best_off = None
            with self._obs_lock:
                if target_name and target_name in self.objects:
                    c_xy = np.asarray(self.objects[target_name]['position_xyz'][:2], dtype=np.float64)
                    if float(np.linalg.norm(tcp_xy - c_xy)) < 0.12:
                        best_off = (tcp_xy - c_xy).tolist()
                if best_off is None:
                    best_d = 0.09
                    for obj_info in self.objects.values():
                        c_xy = np.asarray(obj_info['position_xyz'][:2], dtype=np.float64)
                        d = float(np.linalg.norm(tcp_xy - c_xy))
                        if d < best_d:
                            best_d = d
                            best_off = (tcp_xy - c_xy).tolist()
            if best_off is not None:
                self.active_grasp_offset_xy = [round(float(best_off[0]), 4), round(float(best_off[1]), 4)]
        return e.observe()

    def _build_grasp_candidates(self, target, entry, max_candidates=6):
        lo = np.asarray(entry['bbox_min_xyz'], dtype=np.float64)
        hi = np.asarray(entry['bbox_max_xyz'], dtype=np.float64)
        center = (lo + hi) / 2.0
        ex, ey, ez = hi - lo
        candidates = []
        app_z = float(min(0.56, hi[2] + 0.12))
        lift_z = float(min(0.58, hi[2] + 0.14))

        axis_q = entry.get('axis_quat') if self.rua_level and ez < 0.045 else None
        if min(ex, ey) > 0.072 and axis_q is None:
            rim_z = float(max(lo[2] + 0.015, hi[2] - 0.015))
            rim_specs = [
                ([center[0], hi[1] - 0.010, rim_z], [0.0, 1.0, 0.0, 0.0], 'rim_plus_y'),
                ([center[0], lo[1] + 0.010, rim_z], [0.0, 1.0, 0.0, 0.0], 'rim_minus_y'),
                ([lo[0] + 0.010, center[1], rim_z], [0.0, 0.707107, 0.707107, 0.0], 'rim_minus_x'),
                ([hi[0] - 0.010, center[1], rim_z], [0.0, 0.707107, 0.707107, 0.0], 'rim_plus_x'),
            ]
            # For far-side or semi-enclosed objects (e.g. open cabinet drawer, x > 0.64),
            # prefer the near-side (-X) rim first to maximize arm reachability and clear rear walls.
            if self.preferred_grasp_rim:
                rim_specs = sorted(rim_specs, key=lambda x: (0 if x[2] == self.preferred_grasp_rim else 1))
            elif center[0] > 0.64:
                rim_specs = [rim_specs[2], rim_specs[0], rim_specs[1], rim_specs[3]]
            for idx, (pt, q, tag) in enumerate(rim_specs):
                offset_xy = [round(float(pt[0] - center[0]), 4), round(float(pt[1] - center[1]), 4)]
                candidates.append(dict(
                    candidate_key=f'{target}:{tag}',
                    contact_xyz=[round(float(v), 4) for v in pt],
                    approach_xyz=[round(float(pt[0]), 4), round(float(pt[1]), 4), round(app_z, 4)],
                    lift_xyz=[round(float(pt[0]), 4), round(float(pt[1]), 4), round(lift_z, 4)],
                    quat_wxyz=q,
                    grasp_offset_xy=offset_xy,
                    score=round(0.92 - idx * 0.02, 2),
                    provider=f'measured_rim_geometry:{tag}',
                ))
        else:
            # Narrow-axis centroid grasp: works cleanly for cylinders, bottles, cans, AND solid rectangular boxes
            # (e.g. 9cm x 4cm cream cheese / butter box where max(ex,ey)>7.2cm but min(ex,ey)<=7.2cm!).
            if ez < 0.045:
                gz = float(max(0.014, lo[2] + min(0.008, ez * 0.35)))
            else:
                gz = float(max(lo[2] + 0.012, hi[2] - min(0.045, ez * 0.35)))
            # Put jaw opening axis along the NARROWER horizontal dimension FIRST (0.5cm deadband for square objects)!
            if ex < ey - 0.005:
                ori_pair = (([0.0, 0.707107, 0.707107, 0.0], 'centroid_x'), ([0.0, 1.0, 0.0, 0.0], 'centroid_y'))
            else:
                ori_pair = (([0.0, 1.0, 0.0, 0.0], 'centroid_y'), ([0.0, 0.707107, 0.707107, 0.0], 'centroid_x'))
            if self.rua_level:
                gz = rua_geometry.depth(lo[2], hi[2])
                if axis_q is not None:
                    ori_pair = ((axis_q, 'oriented_narrow'),) + tuple(
                        (q, tag) for q, tag in ori_pair if abs(np.dot(q, axis_q)) < .997)
            for idx, (q, tag) in enumerate(ori_pair):
                candidates.append(dict(
                    candidate_key=f'{target}:{tag}',
                    contact_xyz=[round(float(center[0]), 4), round(float(center[1]), 4), round(gz, 4)],
                    approach_xyz=[round(float(center[0]), 4), round(float(center[1]), 4), round(app_z, 4)],
                    lift_xyz=[round(float(center[0]), 4), round(float(center[1]), 4), round(lift_z, 4)],
                    quat_wxyz=q,
                    grasp_offset_xy=[0.0, 0.0],
                    score=round(0.90 - idx * 0.02, 2),
                    provider=f'measured_centroid_geometry:{tag}',
                ))

        # Query Contact-GraspNet (:8115) for learned 6-DoF candidates (relaxed tilt <= -0.20)
        try:
            if entry.get('mask') is not None:
                _, cam = self._get_camera(entry.get('camera', 'agentview'))
                obj_cam, _ = _project_cam(cam, entry['mask'])
                scene_cam, _ = _project_cam(cam)
                if len(obj_cam) >= 24 and len(scene_cam) >= 24:
                    from cap_harness.contracts import PointCloud
                    from cap_harness.providers.graspnet.client import GraspNetProvider
                    gp = GraspNetProvider(self.graspnet_url, timeout_s=20, max_retries=0)
                    gres = gp.generate_grasps(
                        PointCloud(obj_cam, 'camera'),
                        scene_point_cloud=PointCloud(scene_cam[::4], 'camera'),
                        max_candidates=4,
                    )
                    if gres.ok and gres.grasps:
                        T_cb = _pose_to_matrix(cam.camera_pose)
                        R_cb, t_cb = T_cb[:3, :3], T_cb[:3, 3]
                        for g_idx, g in enumerate(sorted(gres.grasps, key=lambda x: x.score, reverse=True)):
                            pos = R_cb @ np.asarray(g.pose.position) + t_cb
                            gq = np.asarray(g.pose.quaternion_wxyz)
                            rot = R_cb @ Rotation.from_quat([gq[1], gq[2], gq[3], gq[0]]).as_matrix()
                            if rot[2, 2] > -0.20:
                                continue
                            tcp_pos = pos + rot @ np.array([0.0, 0.0, 0.105])
                            qw = Rotation.from_matrix(rot).as_quat()[[3, 0, 1, 2]].tolist()
                            candidates.append(dict(
                                candidate_key=f'{target}:graspnet_{g_idx}',
                                contact_xyz=[round(float(v), 4) for v in tcp_pos],
                                approach_xyz=[round(float(tcp_pos[0]), 4), round(float(tcp_pos[1]), 4), round(min(0.56, float(tcp_pos[2] + 0.12)), 4)],
                                lift_xyz=[round(float(tcp_pos[0]), 4), round(float(tcp_pos[1]), 4), round(min(0.58, float(tcp_pos[2] + 0.15)), 4)],
                                quat_wxyz=[round(float(v), 5) for v in qw],
                                grasp_offset_xy=[round(float(tcp_pos[0] - center[0]), 4), round(float(tcp_pos[1] - center[1]), 4)],
                                score=round(float(g.score), 4),
                                provider='contact_graspnet',
                            ))
        except Exception:
            pass
        return candidates[:max_candidates]

    def _build_place_candidates(self, target, entry, clearance_m=0.055, offset_xy=None):
        lo = np.asarray(entry['bbox_min_xyz'], dtype=np.float64)
        hi = np.asarray(entry['bbox_max_xyz'], dtype=np.float64)
        center = (lo + hi) / 2.0
        ext = hi - lo

        # Multi-object placement de-confliction (zero GT): if explicit offset_xy is given, shift center by it;
        # else if THIS SAME PHYSICAL destination (within its footprint, NOT a distant same-class instance like plate#0 vs plate#1!)
        # already received a verified placement earlier in this episode, bias gently away along the major axis!
        applied_shift = [0.0, 0.0]
        if offset_xy is not None:
            applied_shift = [float(offset_xy[0]), float(offset_xy[1])]
        else:
            dest_key = _base_query(target)
            all_prev = self.container_placements.get(dest_key) or []
            same_inst_rad = max(0.10, max(float(ext[0]), float(ext[1])) * 0.65)
            prev_pts = [p for p in all_prev if float(np.linalg.norm(center[:2] - np.asarray(p, dtype=np.float64))) <= same_inst_rad]
            if prev_pts and max(float(ext[0]), float(ext[1])) >= 0.14:
                major_axis = 0 if float(ext[0]) >= float(ext[1]) else 1
                shift_mag = min(0.036, max(0.024, float(ext[major_axis]) * 0.20))
                # Pick sign (+ or -) maximizing distance from all previous placements on this destination
                cand_a = center[:2].copy()
                cand_b = center[:2].copy()
                cand_a[major_axis] += shift_mag
                cand_b[major_axis] -= shift_mag
                min_a = min(float(np.linalg.norm(cand_a - np.asarray(p, dtype=np.float64))) for p in prev_pts)
                min_b = min(float(np.linalg.norm(cand_b - np.asarray(p, dtype=np.float64))) for p in prev_pts)
                chosen_sign = 1.0 if min_a >= min_b else -1.0
                applied_shift[major_axis] = round(chosen_sign * shift_mag, 4)

        target_center = center.copy()
        target_center[0] += applied_shift[0]
        target_center[1] += applied_shift[1]

        ox, oy = self.active_grasp_offset_xy if self.held_hint else [0.0, 0.0]
        grasp_q = list(self.active_grasp_quat_wxyz) if self.held_hint else [0.0, 1.0, 0.0, 0.0]

        candidates = []
        # Primary placement preserves grasp orientation so (ox, oy) translates rigidly without rotating!
        px = float(target_center[0] + ox)
        py = float(target_center[1] + oy)
        candidates.append(dict(
            contact_xyz=[round(px, 4), round(py, 4), round(float(hi[2] + clearance_m), 4)],
            approach_xyz=[round(px, 4), round(py, 4), round(float(min(0.56, hi[2] + 0.16)), 4)],
            quat_wxyz=grasp_q,
            applied_grasp_offset_xy=[round(ox, 4), round(oy, 4)],
            applied_deconflict_shift_xy=applied_shift,
            support_center_xyz=[round(float(v), 4) for v in target_center],
            score=0.94,
            provider='measured_support_surface:aligned_orientation',
        ))
        # Fallback placement at default top-down yaw with exact SE(3)-rotated grasp offset
        default_q = [0.0, 1.0, 0.0, 0.0]
        if float(np.linalg.norm(np.asarray(grasp_q) - np.asarray(default_q))) > 0.05:
            R_g = Rotation.from_quat([grasp_q[1], grasp_q[2], grasp_q[3], grasp_q[0]]).as_matrix()
            R_d = Rotation.from_quat([default_q[1], default_q[2], default_q[3], default_q[0]]).as_matrix()
            rot_off = (R_d @ R_g.T) @ np.array([ox, oy, 0.0], dtype=np.float64)
            fx, fy = float(target_center[0] + rot_off[0]), float(target_center[1] + rot_off[1])
            candidates.append(dict(
                contact_xyz=[round(fx, 4), round(fy, 4), round(float(hi[2] + clearance_m), 4)],
                approach_xyz=[round(fx, 4), round(fy, 4), round(float(min(0.56, hi[2] + 0.16)), 4)],
                quat_wxyz=default_q,
                applied_grasp_offset_xy=[round(float(rot_off[0]), 4), round(float(rot_off[1]), 4)],
                applied_deconflict_shift_xy=applied_shift,
                support_center_xyz=[round(float(v), 4) for v in target_center],
                score=0.88,
                provider='measured_support_surface:default_yaw_fallback',
            ))
        return candidates

    def _build_articulated_pull_candidates(self, target, entry, parent_entry=None, distance_m=0.16, direction_xy=None, action='open'):
        """Build a coordinate-free 6-DoF multi-tilt SO(3) handle open/close manifold for embodiment-aware cuRobo search."""
        lo = np.asarray(entry['bbox_min_xyz'], dtype=np.float64)
        hi = np.asarray(entry['bbox_max_xyz'], dtype=np.float64)
        center = (lo + hi) / 2.0

        # Infer outward pull normal from parent cabinet/appliance body -> handle if not explicitly given
        if direction_xy is not None:
            u2 = np.asarray(direction_xy, dtype=np.float64)
            u2 = u2 / max(1e-6, float(np.linalg.norm(u2)))
        elif parent_entry is not None:
            p_lo = np.asarray(parent_entry['bbox_min_xyz'], dtype=np.float64)
            p_hi = np.asarray(parent_entry['bbox_max_xyz'], dtype=np.float64)
            p_c = (p_lo + p_hi) / 2.0
            raw = center[:2] - p_c[:2]
            if float(np.linalg.norm(raw)) < 0.015:
                raw = np.array([-1.0, 0.0], dtype=np.float64)
            # Snap to dominant cardinal outward face normal of the cabinet/drawer
            if abs(raw[0]) >= abs(raw[1]):
                u2 = np.array([math.copysign(1.0, raw[0]), 0.0], dtype=np.float64)
            else:
                u2 = np.array([0.0, math.copysign(1.0, raw[1])], dtype=np.float64)
        else:
            # Default: pull horizontally toward robot base (-X)
            u2 = np.array([-1.0, 0.0], dtype=np.float64)

        outward_dir = np.array([u2[0], u2[1], 0.0], dtype=np.float64)
        motion_dir = (-outward_dir) if action == 'close' else outward_dir
        # Horizontal axis parallel to handle bar: x_axis = [0,0,1] x (-outward_dir)
        x_axis = np.cross(np.array([0.0, 0.0, 1.0], dtype=np.float64), -outward_dir)
        x_axis = x_axis / max(1e-6, float(np.linalg.norm(x_axis)))

        candidates = []
        for idx, tilt_deg in enumerate((48.0, 35.0, 0.0, 64.0)):
            rad = math.radians(tilt_deg)
            # Tool +Z points into the handle (-outward_dir) tilted downward from horizontal
            z_axis = -math.sin(rad) * outward_dir + math.cos(rad) * np.array([0.0, 0.0, -1.0], dtype=np.float64)
            z_axis = z_axis / max(1e-6, float(np.linalg.norm(z_axis)))
            # Tool +Y (jaw opening axis) = z_axis x x_axis -> vertical pinch at 78 deg, perpendicular hook at 0 deg!
            y_axis = np.cross(z_axis, x_axis)
            y_axis = y_axis / max(1e-6, float(np.linalg.norm(y_axis)))
            R = np.column_stack([x_axis, y_axis, z_axis])
            qw = Rotation.from_matrix(R).as_quat()[[3, 0, 1, 2]].tolist()

            if action == 'close':
                # Closed-jaw front push: start just outside the handle face, push smoothly inward by distance_m!
                grasp_pt = center + outward_dir * 0.015
                app_pt = grasp_pt + outward_dir * 0.095 + np.array([0.0, 0.0, 0.03], dtype=np.float64)
                pull_mid = grasp_pt + motion_dir * (float(distance_m) * 0.5)
                pull_end = grasp_pt + motion_dir * float(distance_m)
                retract_pt = pull_end + outward_dir * 0.09 + np.array([0.0, 0.0, 0.06], dtype=np.float64)
            else:
                if tilt_deg >= 30.0:
                    grasp_pt = center - outward_dir * 0.012 + np.array([0.0, 0.0, -0.002], dtype=np.float64)
                    app_pt = grasp_pt - z_axis * 0.105
                else:
                    # Top-down perpendicular hook: approach slightly in front (+outward_dir) to clear upper handles!
                    grasp_pt = center - outward_dir * 0.004
                    app_pt = grasp_pt + outward_dir * 0.075 + np.array([0.0, 0.0, 0.06], dtype=np.float64)
                pull_mid = grasp_pt + motion_dir * (float(distance_m) * 0.5)
                pull_end = grasp_pt + motion_dir * float(distance_m)
                retract_pt = pull_end + np.array([0.0, 0.0, 0.10], dtype=np.float64) if tilt_deg < 30.0 else (pull_end - z_axis * 0.08)

            candidates.append(dict(
                candidate_key=f'{target}:{action}_tilt_{int(tilt_deg)}',
                action=action,
                tilt_deg=int(tilt_deg),
                pull_dir_xyz=[round(float(v), 4) for v in motion_dir],
                approach_xyz=[round(float(v), 4) for v in app_pt],
                contact_xyz=[round(float(v), 4) for v in grasp_pt],
                pull_mid_xyz=[round(float(v), 4) for v in pull_mid],
                pull_end_xyz=[round(float(v), 4) for v in pull_end],
                retract_xyz=[round(float(v), 4) for v in retract_pt],
                quat_wxyz=[round(float(v), 5) for v in qw],
                score=round(0.94 - idx * 0.04, 2),
                provider=f'embodiment_6dof_manifold:{action}_tilt_{int(tilt_deg)}deg',
            ))
        return candidates

    def tools(self, segment):
        b = self
        e = b.episode
        binding = segment.get('task_binding') or {}
        node = next((n for n in e.observe()['system']['task']['nodes'] if n['id'] == binding.get('node_id')), None)
        if node is None:
            raise ValueError('Missing current task binding')
        allowed = node['skills'][0]
        bound_args = node['arguments']

        def _guard(name, args):
            e.checkpoint(segment)
            if name != allowed:
                raise ValueError(f'Primitive {name!r} outside admitted node operation {allowed!r}')
            norm_name, norm_args = validate_libero_skill_call(e.profile, name, args)
            if norm_args != bound_args:
                raise ValueError(f'Primitive {norm_name!r} arguments differ from admitted task node')
            return norm_args

        def _finish(name, payload):
            out = plain(payload)
            segment['primitive_result'] = dict(primitive=name, **out)
            e.event('universal_primitive_finished', segment_id=segment['id'], primitive=name, status=out.get('status', 'unknown'))
            return out

        def prim_localize_3d(query, camera=None, pixel_uv=None):
            a = _guard('localize_3d', {k: v for k, v in dict(query=query, camera=camera, pixel_uv=pixel_uv).items() if v is not None})
            cam_key, cam, insts = b._segment_instances(a['query'], a.get('camera') or 'overview', a.get('pixel_uv'))
            if not insts:
                top_s = round(float(getattr(b, '_last_sam3_top_score', 0.0)), 4)
                return _finish('localize_3d', dict(
                    status='unknown', query=a['query'], camera=cam_key, instances=[],
                    top_score=top_s,
                    reason='low_confidence_segmentation' if top_s > 0 else 'sam3_no_valid_3d_segment',
                    hint='Retry with a simpler visual description (color + shape/category, e.g. "black bowl", "white cup", "cookie box", "wooden cabinet").',
                ))
            som_ref = f'som-{b.tick:06d}.png'
            try:
                _render_som_image(cam.rgb, insts, e.directory / som_ref)
            except Exception:
                som_ref = None
            crop_ref = f'crops-{b.tick:06d}.png'
            try:
                if _render_crop_sheet(cam.rgb, insts, e.directory / crop_ref) is None:
                    crop_ref = None
            except Exception:
                crop_ref = None
            public_instances = []
            with b._obs_lock:
                for idx, inst in enumerate(insts):
                    key = f"{a['query']}#{idx}"
                    b.objects[key] = inst
                    if idx == 0:
                        b.objects[a['query']] = inst
                    if key not in b.baselines:
                        b.baselines[key] = list(inst['position_xyz'])
                    if idx == 0 and a['query'] not in b.baselines:
                        b.baselines[a['query']] = list(inst['position_xyz'])
                    public_instances.append(dict(
                        id=key,
                        index=idx,
                        score=inst['score'],
                        position_xyz=[round(x, 4) for x in inst['position_xyz']],
                        bbox_min_xyz=[round(x, 4) for x in inst['bbox_min_xyz']],
                        bbox_max_xyz=[round(x, 4) for x in inst['bbox_max_xyz']],
                        extent_xyz=[round(x, 4) for x in inst['extent_xyz']],
                        uv_center=[round(x, 1) for x in inst['uv_center']],
                    ))
            primary = public_instances[0]
            with b._obs_lock:
                loc_summary = {
                    k: {'bbox_min_xyz': v['bbox_min_xyz'], 'bbox_max_xyz': v['bbox_max_xyz'], 'position_xyz': v['position_xyz'], 'uv_center': v.get('uv_center')}
                    for k, v in b.objects.items()
                }
            return _finish('localize_3d', dict(
                status='verified',
                query=a['query'],
                camera=cam_key,
                som_image_ref=som_ref,
                crop_image_ref=crop_ref,
                instance_count=len(public_instances),
                position_xyz=primary['position_xyz'],
                bbox_min_xyz=primary['bbox_min_xyz'],
                bbox_max_xyz=primary['bbox_max_xyz'],
                extent_xyz=primary['extent_xyz'],
                instances=public_instances,
                spatial_relations=compute_spatial_relations(loc_summary),
                evidence_source='open_vocab_sam3_calibrated_rgbd',
            ))

        def prim_propose_contact(target, mode, max_candidates=None):
            a = _guard('propose_contact', {k: v for k, v in dict(target=target, mode=mode, max_candidates=max_candidates).items() if v is not None})
            max_c = a.get('max_candidates', 4)
            entry = b._resolve_object_entry(a['target'])
            if entry is None:
                return _finish('propose_contact', dict(status='unknown', target=a['target'], mode=a['mode'],
                                                       candidates=[], reason='target_not_localized'))

            lo = np.asarray(entry['bbox_min_xyz'], dtype=np.float64)
            hi = np.asarray(entry['bbox_max_xyz'], dtype=np.float64)
            center = (lo + hi) / 2.0
            candidates = []

            if a['mode'] == 'grasp':
                candidates = b._build_grasp_candidates(a['target'], entry, max_candidates=max_c)
                if candidates:
                    b.active_grasp_offset_xy = list(candidates[0].get('grasp_offset_xy', [0.0, 0.0]))
                    b.active_grasp_quat_wxyz = list(candidates[0].get('quat_wxyz', [0.0, 1.0, 0.0, 0.0]))
            elif a['mode'] == 'place':
                candidates = b._build_place_candidates(a['target'], entry, clearance_m=0.055)
            elif a['mode'] == 'press':
                candidates.append(dict(
                    contact_xyz=[round(float(center[0]), 4), round(float(center[1]), 4), round(float(hi[2]), 4)],
                    approach_xyz=[round(float(center[0]), 4), round(float(center[1]), 4), round(float(hi[2] + 0.09), 4)],
                    quat_wxyz=[0.0, 1.0, 0.0, 0.0],
                    score=0.90,
                    provider='top_surface_normal',
                ))
            elif a['mode'] == 'push':
                pz = float(max(lo[2] + 0.01, min(hi[2] - 0.005, center[2])))
                for sign, push_dir in ((-1.0, 1.0), (1.0, -1.0)):
                    ex_pt = float(lo[0] - 0.045) if sign < 0 else float(hi[0] + 0.045)
                    candidates.append(dict(
                        contact_xyz=[round(ex_pt, 4), round(float(center[1]), 4), round(pz, 4)],
                        approach_xyz=[round(ex_pt, 4), round(float(center[1]), 4), round(float(hi[2] + 0.10), 4)],
                        push_delta_xyz=[round(push_dir * 0.12, 4), 0.0, 0.0],
                        quat_wxyz=[0.0, 1.0, 0.0, 0.0],
                        score=0.85,
                        provider='lateral_surface_normal',
                    ))

            return _finish('propose_contact', dict(
                status='verified' if candidates else 'unknown',
                target=a['target'],
                mode=a['mode'],
                candidates=candidates[:max_c],
            ))

        def prim_look_at(target_xyz, camera=None, distance_m=None):
            a = _guard('look_at', {k: v for k, v in dict(target_xyz=target_xyz, camera=camera, distance_m=distance_m).items() if v is not None})
            target = np.asarray(a['target_xyz'], dtype=np.float64)
            cam_pose = target + np.array([0.0, 0.0, float(a.get('distance_m', 0.25))])
            cam_pose[2] = float(min(0.58, max(0.14, cam_pose[2])))
            _check_in_workspace(cam_pose.tolist(), e.profile, 'look_at_pose')
            traj = b._plan_pose(segment, cam_pose, np.array([0.0, 1.0, 0.0, 0.0]))
            b._move_trajectory(segment, traj)
            snap = e.observe()
            wrist_ref = f'lookat-wrist-{b.tick:06d}.png'
            try:
                _, wcam = b._get_camera('wrist')
                Image.fromarray(np.asarray(wcam.rgb, dtype=np.uint8)).save(e.directory / wrist_ref)
            except Exception:
                wrist_ref = snap.get('wrist_image_ref')
            return _finish('look_at', dict(
                status='verified',
                camera=a.get('camera') or 'wrist',
                tcp_xyz=snap.get('tcp_xyz'),
                wrist_image_ref=wrist_ref,
            ))

        def prim_move_free(arm, target_xyz, target_wxyz, exclude_object=None, held_bounds_xyz=None, speed_scale=None):
            a = _guard('move_free', {k: v for k, v in dict(
                arm=arm, target_xyz=target_xyz, target_wxyz=target_wxyz,
                exclude_object=exclude_object, held_bounds_xyz=held_bounds_xyz, speed_scale=speed_scale
            ).items() if v is not None})
            before = e.used['motion_steps']
            traj = b._plan_pose(
                segment, np.asarray(a['target_xyz']), np.asarray(a['target_wxyz']),
                exclude=a.get('exclude_object'), held_bounds_xyz=a.get('held_bounds_xyz'),
            )
            b._move_trajectory(segment, traj)
            snap = e.observe()
            return _finish('move_free', dict(
                status='verified', arm=a['arm'], tcp_xyz=snap.get('tcp_xyz'),
                tcp_wxyz=snap.get('tcp_wxyz'), collision_aware=True,
                motion_steps=e.used['motion_steps'] - before,
            ))

        def prim_move_compliant(arm, delta_xyz, frame, stiffness=None, stop_on_force_n=None, speed_scale=None):
            a = _guard('move_compliant', {k: v for k, v in dict(
                arm=arm, delta_xyz=delta_xyz, frame=frame,
                stiffness=stiffness, stop_on_force_n=stop_on_force_n, speed_scale=speed_scale
            ).items() if v is not None})
            snap = e.observe()
            start_xyz = np.asarray(snap['tcp_xyz'], dtype=np.float64)
            quat = np.asarray(snap['tcp_wxyz'], dtype=np.float64)
            delta = np.asarray(a['delta_xyz'], dtype=np.float64)
            if a['frame'] == 'tool':
                rot = Rotation.from_quat([quat[1], quat[2], quat[3], quat[0]]).as_matrix()
                delta = rot @ delta
            target = start_xyz + delta
            _check_in_workspace(target.tolist(), e.profile, 'move_compliant_end_xyz')
            traj = b._plan_pose(segment, target, quat, contact_corridor=(start_xyz, target))
            b._move_trajectory(segment, traj)
            end_snap = e.observe()
            end_xyz = np.asarray(end_snap['tcp_xyz'], dtype=np.float64)
            return _finish('move_compliant', dict(
                status='verified', arm=a['arm'],
                start_tcp_xyz=start_xyz.tolist(), end_tcp_xyz=end_xyz.tolist(),
                traveled_m=round(float(np.linalg.norm(end_xyz - start_xyz)), 4),
                termination='target_reached',
            ))

        def prim_rotate_tool(arm, axis, angle_rad, frame=None, stop_on_torque_nm=None):
            a = _guard('rotate_tool', {k: v for k, v in dict(
                arm=arm, axis=axis, angle_rad=angle_rad, frame=frame, stop_on_torque_nm=stop_on_torque_nm
            ).items() if v is not None})
            snap = e.observe()
            xyz = np.asarray(snap['tcp_xyz'], dtype=np.float64)
            q = np.asarray(snap['tcp_wxyz'], dtype=np.float64)
            cur = Rotation.from_quat([q[1], q[2], q[3], q[0]])
            vec = {'x': [1.0, 0.0, 0.0], 'y': [0.0, 1.0, 0.0], 'z': [0.0, 0.0, 1.0]}[a['axis']]
            delta_rot = Rotation.from_rotvec(np.asarray(vec) * float(a['angle_rad']))
            nxt = (cur * delta_rot) if a.get('frame', 'tool') == 'tool' else (delta_rot * cur)
            nxt_q = nxt.as_quat()[[3, 0, 1, 2]]
            traj = b._plan_pose(segment, xyz, nxt_q)
            b._move_trajectory(segment, traj)
            end_snap = e.observe()
            return _finish('rotate_tool', dict(
                status='verified', arm=a['arm'], end_tcp_wxyz=end_snap.get('tcp_wxyz'),
                rotated_rad=float(a['angle_rad']),
            ))

        def prim_control_ee(arm, command, width_m=None, max_force_n=None, preset=None):
            a = _guard('control_ee', {k: v for k, v in dict(
                arm=arm, command=command, width_m=width_m, max_force_n=max_force_n, preset=preset
            ).items() if v is not None})
            cmd = a['command']
            target_grip = (1.0 if a['width_m'] > 0.04 else 0.0) if cmd == 'width' else (1.0 if cmd == 'open' else 0.0)
            snap = b._drive_gripper(segment, target_grip)
            return _finish('control_ee', dict(
                status='verified', arm=a['arm'], command=cmd,
                gripper_normalized=snap.get('gripper_normalized'),
                measured_width_m=snap.get('gripper_width_m'),
                last_gripper_command=snap.get('last_gripper_command'),
            ))

        def prim_retract_safe(arm, distance_m=None, mode=None):
            a = _guard('retract_safe', {k: v for k, v in dict(arm=arm, distance_m=distance_m, mode=mode).items() if v is not None})
            snap = e.observe()
            start_xyz = np.asarray(snap['tcp_xyz'], dtype=np.float64)
            quat = np.asarray(snap['tcp_wxyz'], dtype=np.float64)
            target = start_xyz + np.array([0.0, 0.0, float(a.get('distance_m', 0.10))])
            _check_in_workspace(target.tolist(), e.profile, 'retract_target_xyz')
            traj = b._plan_pose(segment, target, quat, contact_corridor=(start_xyz, target))
            b._move_trajectory(segment, traj)
            end_snap = e.observe()
            return _finish('retract_safe', dict(
                status='verified', arm=a['arm'], mode=a.get('mode', 'vertical_clearance'),
                end_tcp_xyz=end_snap.get('tcp_xyz'), preserved_gripper=True,
                gripper_normalized=end_snap.get('gripper_normalized'),
            ))

        def prim_verify_state(predicates, expectation=None):
            a = _guard('verify_state', {k: v for k, v in dict(predicates=predicates, expectation=expectation).items() if v is not None})
            res = b.verify({'all': a['predicates']}, e.observe())
            return _finish('verify_state', dict(
                status=res.get('status', 'unknown'),
                checks=res,
            ))

        def prim_execute_grasp_transaction(arm, target, max_retries=None):
            """Contracted self-healing grasp transaction (S1 fast closed-loop, zero simulator ground truth)."""
            a = _guard('execute_grasp_transaction', {k: v for k, v in dict(
                arm=arm, target=target, max_retries=max_retries
            ).items() if v is not None})
            target_name = a['target']
            max_tries = int(a.get('max_retries', 3))
            entry = b._resolve_object_entry(target_name)
            if entry is None:
                return _finish('execute_grasp_transaction', dict(
                    status='unknown', arm=a['arm'], target=target_name,
                    reason='target_not_localized', attempts=[],
                ))
            if b.rua_level >= 2 and b.last_release and b.last_release['object'] == target_name:
                # Don't execute stale pre-release coordinates behind an occlusion.
                _, _, observed = b._segment_instances(_base_query(target_name), 'overview')
                if len(observed) != 1:
                    return _finish('execute_grasp_transaction', dict(status='unknown',
                        reason='released_instance_needs_relocalization', target=target_name, attempts=[]))
                entry = observed[0]
                with b._obs_lock:
                    b.objects[target_name] = entry
            all_cands = b._build_grasp_candidates(target_name, entry, max_candidates=6)
            if not all_cands:
                return _finish('execute_grasp_transaction', dict(
                    status='unknown', arm=a['arm'], target=target_name,
                    reason='no_grasp_candidates', attempts=[],
                ))
            # Feasibility Tabu Cache pruning: skip previously failed candidate keys for this target
            filtered = [c for c in all_cands if c.get('candidate_key') not in b.failed_grasp_keys]
            if b.rua_level >= 2:
                filtered = rua_geometry.distinct(all_cands, b.retired_contacts)
                if not filtered:
                    return _finish('execute_grasp_transaction', dict(
                        status='unknown', reason='unchanged_exhausted_contacts_relocalize', attempts=[],
                        target=target_name, arm=a['arm']))
            elif not filtered:
                # Reset tabu for this target if every candidate was exhausted
                b.failed_grasp_keys = {k for k in b.failed_grasp_keys if not k.startswith(f'{target_name}:')}
                filtered = list(all_cands)

            attempts = []
            last_ver = None
            for cand in filtered[:max_tries]:
                ckey = cand.get('candidate_key') or cand.get('provider', 'cand')
                app = np.asarray(cand['approach_xyz'], dtype=np.float64)
                con = np.asarray(cand['contact_xyz'], dtype=np.float64)
                lift = np.asarray(cand['lift_xyz'], dtype=np.float64)
                q = np.asarray(cand['quat_wxyz'], dtype=np.float64)
                att = dict(candidate_key=ckey, provider=cand.get('provider'), approach_xyz=cand['approach_xyz'], contact_xyz=cand['contact_xyz'])
                if b.rua_level >= 2:
                    b.retired_contacts.append((ckey, con.copy()))
                try:
                    snap_pre = e.observe()
                    if snap_pre.get('last_gripper_command') != 'open' or (snap_pre.get('gripper_normalized') or 0.0) < 0.70:
                        b._drive_gripper(segment, 1.0)

                    # 1. Full-collision approach above object
                    traj_app = b._plan_pose(segment, app, q, exclude=target_name, contact_corridor=None)
                    b._move_trajectory(segment, traj_app)

                    # 2. Narrow-corridor descent into contact (0.095m, fallback 0.115m for tight drawers)
                    corridor_used = 0.095
                    try:
                        traj_des = b._plan_pose(segment, con, q, exclude=target_name, contact_corridor=(app, con), corridor_radius=0.095)
                    except ValueError:
                        corridor_used = 0.115
                        traj_des = b._plan_pose(segment, con, q, exclude=target_name, contact_corridor=(app, con), corridor_radius=0.115)
                    b._move_trajectory(segment, traj_des)

                    # 3. Close gripper and record public grasp offset & orientation
                    b._drive_gripper(segment, 0.0, target_name=target_name, grasp_quat=cand['quat_wxyz'])

                    # 4. Lift vertically out of contact corridor (with ceiling fallback)
                    try:
                        traj_lift = b._plan_pose(segment, lift, q, exclude=target_name, contact_corridor=(con, lift), corridor_radius=corridor_used)
                    except ValueError:
                        alt_lift = np.array([con[0], con[1], min(0.56, con[2] + 0.11)], dtype=np.float64)
                        traj_lift = b._plan_pose(segment, alt_lift, q, exclude=target_name, contact_corridor=(con, alt_lift), corridor_radius=corridor_used)
                    b._move_trajectory(segment, traj_lift)

                    # 5. Mandatory 3-valued public postcondition verification: holding(target)
                    snap_post = e.observe()
                    ver = b.verify({'all': [{'predicate': 'holding', 'object': target_name}]}, snap_post)
                    last_ver = ver
                    att['verification_status'] = ver.get('status')
                    att['verification_reason'] = (ver.get('conditions') or [{}])[0].get('reason')
                    attempts.append(att)

                    if ver.get('status') == 'verified':
                        if b.rua_level >= 2:
                            b.retired_contacts.pop()
                            b.last_release = None
                        if b.rua_level:
                            b.grasp_depth = float(con[2] - entry['bbox_min_xyz'][2])
                        return _finish('execute_grasp_transaction', dict(
                            status='verified',
                            arm=a['arm'],
                            target=target_name,
                            selected_candidate=ckey,
                            provider=cand.get('provider'),
                            grasp_offset_xy=list(b.active_grasp_offset_xy),
                            grasp_quat_wxyz=list(b.active_grasp_quat_wxyz),
                            tcp_xyz=snap_post.get('tcp_xyz'),
                            gripper_normalized=snap_post.get('gripper_normalized'),
                            attempts=attempts,
                            verification=ver,
                        ))
                    # Failed or unknown holding -> prune candidate & open gripper before retrying
                    b.failed_grasp_keys.add(ckey)
                    b._drive_gripper(segment, 1.0)
                except Halt:
                    raise
                except Exception as exc:
                    att['error'] = str(exc)
                    attempts.append(att)
                    b.failed_grasp_keys.add(ckey)
                    try:
                        b._drive_gripper(segment, 1.0)
                    except Exception:
                        pass

            final_st = 'unknown' if (last_ver and last_ver.get('status') == 'unknown') else 'failed'
            return _finish('execute_grasp_transaction', dict(
                status=final_st,
                arm=a['arm'],
                target=target_name,
                reason='all_grasp_attempts_failed_or_unverified',
                attempts=attempts,
                failed_tabu_count=len(b.failed_grasp_keys),
                verification=last_ver,
            ))

        def prim_execute_place_transaction(arm, target, held_object=None, clearance_m=None, relation=None, offset_xy=None):
            """Contracted center-aligned placement transaction with 3-valued verification, active occlusion retry, and multi-object de-confliction."""
            a = _guard('execute_place_transaction', {k: v for k, v in dict(
                arm=arm, target=target, held_object=held_object, clearance_m=clearance_m, relation=relation, offset_xy=offset_xy
            ).items() if v is not None})
            dest_name = a['target']
            obj_name = a.get('held_object') or b.last_grasped_target or b.held_hint
            rel = a.get('relation') or 'on'
            if not obj_name:
                return _finish('execute_place_transaction', dict(
                    status='unknown', arm=a['arm'], target=dest_name,
                    reason='missing_held_object_reference',
                ))
            clearance = float(a.get('clearance_m', 0.042 if rel == 'on' else 0.055))
            entry = b._resolve_object_entry(dest_name)
            if entry is None:
                return _finish('execute_place_transaction', dict(
                    status='unknown', arm=a['arm'], target=dest_name, held_object=obj_name,
                    reason='destination_not_localized',
                ))

            if b.rua_level and 'clearance_m' not in a and b.held_hint == obj_name and b.grasp_depth is not None:
                # Account for the distance from the contact to the bottom of the held object.
                clearance = float(np.clip(b.grasp_depth + .009, .022, .115))
            cands = b._build_place_candidates(dest_name, entry, clearance_m=clearance, offset_xy=a.get('offset_xy'))
            used_cand = None
            plan_errors = []
            for cand in cands:
                app = np.asarray(cand['approach_xyz'], dtype=np.float64)
                con = np.asarray(cand['contact_xyz'], dtype=np.float64)
                q = np.asarray(cand['quat_wxyz'], dtype=np.float64)
                try:
                    # 1. Full-collision approach above destination
                    traj_app = b._plan_pose(segment, app, q, exclude=None, contact_corridor=None)
                    b._move_trajectory(segment, traj_app)
                    # 2. Narrow-corridor descent to release height
                    try:
                        traj_des = b._plan_pose(segment, con, q, exclude=None, contact_corridor=(app, con), corridor_radius=0.095)
                    except ValueError:
                        traj_des = b._plan_pose(segment, con, q, exclude=None, contact_corridor=(app, con), corridor_radius=0.115)
                    b._move_trajectory(segment, traj_des)
                    used_cand = cand
                    break
                except Halt:
                    raise
                except Exception as exc:
                    plan_errors.append(f"{cand.get('provider')}: {exc}")

            if used_cand is None:
                return _finish('execute_place_transaction', dict(
                    status='failed', arm=a['arm'], target=dest_name, held_object=obj_name,
                    reason='place_motion_planning_failed', errors=plan_errors,
                ))

            # 3. Release object cleanly
            b._drive_gripper(segment, 1.0)

            if b.rua_level >= 2:
                b.last_release = dict(object=obj_name, destination=dest_name, tick=b.tick)
            b.grasp_depth = None
            # 4. Retract vertically out of sightline
            app = np.asarray(used_cand['approach_xyz'], dtype=np.float64)
            con = np.asarray(used_cand['contact_xyz'], dtype=np.float64)
            q = np.asarray(used_cand['quat_wxyz'], dtype=np.float64)
            try:
                traj_ret = b._plan_pose(segment, app, q, exclude=None, contact_corridor=(con, app), corridor_radius=0.095)
                b._move_trajectory(segment, traj_ret)
            except Exception:
                pass

            # 5. Mandatory 3-valued public verification: on/inside(obj, dest) AND empty_gripper
            place_pred = (
                {'predicate': 'inside', 'object': obj_name, 'container': dest_name}
                if rel == 'inside'
                else {'predicate': 'on', 'object': obj_name, 'support': dest_name}
            )
            preds = [place_pred, {'predicate': 'empty_gripper'}]
            snap_post = e.observe()
            ver = b.verify({'all': preds}, snap_post)
            active_occlusion_retried = False

            # 6. Active occlusion resolution if verdict is 'unknown': retract higher to clear camera FOV and re-verify once
            if ver.get('status') == 'unknown':
                active_occlusion_retried = True
                cur_xyz = np.asarray(snap_post.get('tcp_xyz') or app, dtype=np.float64)
                cur_q = np.asarray(snap_post.get('tcp_wxyz') or q, dtype=np.float64)
                higher = np.array([cur_xyz[0], cur_xyz[1], min(0.58, cur_xyz[2] + 0.08)], dtype=np.float64)
                try:
                    traj_hi = b._plan_pose(segment, higher, cur_q, exclude=None, contact_corridor=(cur_xyz, higher), corridor_radius=0.095)
                    b._move_trajectory(segment, traj_hi)
                    snap_post = e.observe()
                    ver = b.verify({'all': preds}, snap_post)
                except Exception:
                    pass

            if ver.get('status') == 'verified':
                sc = used_cand.get('support_center_xyz') or entry['position_xyz']
                b.container_placements.setdefault(_base_query(dest_name), []).append([float(sc[0]), float(sc[1])])

            return _finish('execute_place_transaction', dict(
                status=ver.get('status', 'unknown'),
                arm=a['arm'],
                target=dest_name,
                held_object=obj_name,
                relation=rel,
                place_pose=used_cand,
                active_occlusion_retried=active_occlusion_retried,
                tcp_xyz=snap_post.get('tcp_xyz'),
                gripper_normalized=snap_post.get('gripper_normalized'),
                verification=ver,
            ))

        def prim_execute_articulated_transaction(arm, target, parent_object=None, distance_m=None, direction_xy=None, max_retries=None, action=None):
            """Embodiment-aware 6-DoF articulated open/close transaction (URDF + cuRobo multi-tilt search + 3D moved verification)."""
            a = _guard('execute_articulated_transaction', {k: v for k, v in dict(
                arm=arm, target=target, parent_object=parent_object, distance_m=distance_m,
                direction_xy=direction_xy, max_retries=max_retries, action=action
            ).items() if v is not None})
            target_name = a['target']
            parent_name = a.get('parent_object')
            dist_m = float(a.get('distance_m', 0.16))
            max_tries = int(a.get('max_retries', 3))
            art_action = a.get('action') or 'open'

            entry = b._resolve_object_entry(target_name)
            if entry is None:
                return _finish('execute_articulated_transaction', dict(
                    status='unknown', arm=a['arm'], target=target_name, action=art_action, reason='handle_not_localized', attempts=[],
                ))
            parent_entry = b._resolve_object_entry(parent_name) if parent_name else None
            if parent_entry is None and not a.get('direction_xy'):
                # Try to find a nearby large container/cabinet already localized in b.objects
                with b._obs_lock:
                    hc = np.asarray(entry['position_xyz'], dtype=np.float64)
                    best_p, best_d = None, 0.35
                    for k, v in b.objects.items():
                        if _base_query(k) == _base_query(target_name):
                            continue
                        ext = v.get('extent_xyz') or [0, 0, 0]
                        if max(ext) < 0.15:
                            continue
                        d = float(np.linalg.norm(np.asarray(v['position_xyz'][:2]) - hc[:2]))
                        if d < best_d:
                            best_d = d
                            best_p = (k, v)
                    if best_p is not None:
                        parent_name, parent_entry = best_p

            # Snapshot pre-action handle position so close/open measures displacement from THIS action!
            pre_handle_pos = list(entry['position_xyz'])
            with b._obs_lock:
                b.baselines[target_name] = pre_handle_pos

            cands = b._build_articulated_pull_candidates(
                target_name, entry, parent_entry=parent_entry, distance_m=dist_m, direction_xy=a.get('direction_xy'), action=art_action
            )
            filtered = [c for c in cands if c.get('candidate_key') not in b.failed_grasp_keys] or list(cands)
            contact_excludes = [x for x in (target_name, parent_name) if x]

            attempts = []
            last_ver = None
            for cand in filtered[:max_tries]:
                ckey = cand['candidate_key']
                app = np.asarray(cand['approach_xyz'], dtype=np.float64)
                con = np.asarray(cand['contact_xyz'], dtype=np.float64)
                mid = np.asarray(cand['pull_mid_xyz'], dtype=np.float64)
                end = np.asarray(cand['pull_end_xyz'], dtype=np.float64)
                ret = np.asarray(cand['retract_xyz'], dtype=np.float64)
                q = np.asarray(cand['quat_wxyz'], dtype=np.float64)
                att = dict(candidate_key=ckey, action=art_action, tilt_deg=cand['tilt_deg'], pull_dir_xyz=cand['pull_dir_xyz'])
                try:
                    snap_pre = e.observe()
                    if art_action == 'close':
                        if snap_pre.get('last_gripper_command') != 'closed' or (snap_pre.get('gripper_normalized') or 1.0) > 0.25:
                            b._drive_gripper(segment, 0.0)
                    else:
                        if snap_pre.get('last_gripper_command') != 'open' or (snap_pre.get('gripper_normalized') or 0.0) < 0.70:
                            b._drive_gripper(segment, 1.0)
                    # 1. Full-collision pre-approach (proves URDF clears cabinet/surroundings at this tilt!)
                    traj_app = b._plan_pose(segment, app, q, exclude=None, contact_corridor=None)
                    b._move_trajectory(segment, traj_app)
                    # 2. Target-excluded contact engagement onto handle bar / drawer face
                    traj_in = b._plan_pose(segment, con, q, exclude=contact_excludes, contact_corridor=(app, con), corridor_radius=0.14)
                    b._move_trajectory(segment, traj_in)
                    # 3. Clamp handle bar (only for open/pull; close already pushes with closed jaws!)
                    if art_action != 'close':
                        snap_grip = b._drive_gripper(segment, 0.0)
                        att['handle_grip_normalized'] = round(float(snap_grip.get('gripper_normalized') or 0.0), 4)
                    # 4. Two-step smooth articulated pull/push along axis
                    traj_p1 = b._plan_pose(segment, mid, q, exclude=contact_excludes, contact_corridor=(con, mid), corridor_radius=0.14)
                    b._move_trajectory(segment, traj_p1)
                    traj_p2 = b._plan_pose(segment, end, q, exclude=contact_excludes, contact_corridor=(mid, end), corridor_radius=0.14)
                    b._move_trajectory(segment, traj_p2)
                    # 5. Release/open gripper and retract cleanly
                    b._drive_gripper(segment, 1.0)
                    try:
                        traj_ret = b._plan_pose(segment, ret, q, exclude=contact_excludes, contact_corridor=(end, ret), corridor_radius=0.14)
                        b._move_trajectory(segment, traj_ret)
                    except Exception:
                        pass
                    # 6. Mandatory 3-valued public displacement check (3D moved >= 0.05m)
                    snap_post = e.observe()
                    ver = b.verify({'all': [{'predicate': 'moved', 'object': target_name, 'min_distance_m': 0.05}]}, snap_post)
                    last_ver = ver
                    att['verification_status'] = ver.get('status')
                    att['verification_reason'] = (ver.get('conditions') or [{}])[0].get('reason')
                    attempts.append(att)
                    if ver.get('status') == 'verified':
                        extra_cav = {}
                        if art_action == 'open':
                            # Register public geometric virtual target for the newly opened drawer tray cavity
                            # strictly behind the pulled handle along -outward_dir (zero simulator GT!).
                            pdir = np.asarray(cand['pull_dir_xyz'], dtype=np.float64)
                            disp = float((ver.get('conditions') or [{}])[0].get('displacement_3d_m') or (dist_m * 0.75))
                            actual_pull = max(0.08, min(dist_m, disp))
                            cav_center = con + pdir * max(0.015, actual_pull - 0.075)
                            cav_center[2] = float(entry['position_xyz'][2])
                            cav_entry = dict(
                                position_xyz=[round(float(v), 4) for v in cav_center],
                                bbox_min_xyz=[round(float(cav_center[0] - 0.075), 4), round(float(cav_center[1] - 0.075), 4), round(float(cav_center[2] - 0.030), 4)],
                                bbox_max_xyz=[round(float(cav_center[0] + 0.075), 4), round(float(cav_center[1] + 0.075), 4), round(float(cav_center[2] + 0.030), 4)],
                                extent_xyz=[0.15, 0.15, 0.06],
                                score=1.0,
                                camera='agentview',
                                mask=None,
                            )
                            with b._obs_lock:
                                b.objects['opened_drawer_cavity'] = cav_entry
                            extra_cav = dict(
                                opened_cavity_target='opened_drawer_cavity',
                                opened_cavity_center_xyz=cav_entry['position_xyz'],
                            )
                        return _finish('execute_articulated_transaction', dict(
                            status='verified', arm=a['arm'], target=target_name, parent_object=parent_name,
                            action=art_action, selected_candidate=ckey, tilt_deg=cand['tilt_deg'], pull_dir_xyz=cand['pull_dir_xyz'],
                            attempts=attempts, verification=ver, tcp_xyz=snap_post.get('tcp_xyz'),
                            **extra_cav,
                        ))
                    b.failed_grasp_keys.add(ckey)
                except Halt:
                    raise
                except Exception as exc:
                    att['error'] = str(exc)
                    attempts.append(att)
                    b.failed_grasp_keys.add(ckey)
                    try:
                        b._drive_gripper(segment, 1.0)
                    except Exception:
                        pass

            final_st = 'unknown' if (last_ver and last_ver.get('status') == 'unknown') else 'failed'
            return _finish('execute_articulated_transaction', dict(
                status=final_st, arm=a['arm'], target=target_name, parent_object=parent_name, action=art_action,
                reason='all_articulated_6dof_candidates_failed',
                feasibility_feedback=attempts, verification=last_ver,
            ))

        def prim_execute_push_transaction(arm, target, goal_xyz, clearance_z=None):
            """Embodiment-aware contact push transaction with automatic direct vs 2-leg obstacle-clearing decomposition."""
            a = _guard('execute_push_transaction', {k: v for k, v in dict(
                arm=arm, target=target, goal_xyz=goal_xyz, clearance_z=clearance_z
            ).items() if v is not None})
            target_name = a['target']
            goal = np.asarray(a['goal_xyz'], dtype=np.float64)
            entry = b._resolve_object_entry(target_name)
            if entry is None:
                return _finish('execute_push_transaction', dict(
                    status='unknown', arm=a['arm'], target=target_name, reason='target_not_localized',
                ))

            lo = np.asarray(entry['bbox_min_xyz'], dtype=np.float64)
            hi = np.asarray(entry['bbox_max_xyz'], dtype=np.float64)
            center = (lo + hi) / 2.0
            rad = float(max(hi[0] - lo[0], hi[1] - lo[1]) / 2.0)
            push_z = float(a.get('clearance_z', max(0.015, hi[2] + 0.005)))
            q_push = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float64)

            def _run_push_leg(cur_xy, dst_xy, leg_tag):
                vec = dst_xy - cur_xy
                d_leg = float(np.linalg.norm(vec))
                if d_leg < 0.025:
                    return True, None
                u = vec / d_leg
                s_pt = np.array([cur_xy[0] - u[0] * (rad + 0.025), cur_xy[1] - u[1] * (rad + 0.025), push_z], dtype=np.float64)
                e_pt = np.array([dst_xy[0] - u[0] * (rad + 0.005), dst_xy[1] - u[1] * (rad + 0.005), push_z], dtype=np.float64)
                a_pt = np.array([s_pt[0], s_pt[1], min(0.52, max(0.24, push_z + 0.22))], dtype=np.float64)
                up_pt = np.array([e_pt[0], e_pt[1], min(0.52, max(0.18, push_z + 0.14))], dtype=np.float64)
                _check_in_workspace(s_pt.tolist(), e.profile, f'{leg_tag}_start')
                _check_in_workspace(e_pt.tolist(), e.profile, f'{leg_tag}_end')
                # Close jaws to form rigid narrow pusher
                snap_g = e.observe()
                if snap_g.get('last_gripper_command') != 'closed' or (snap_g.get('gripper_normalized') or 1.0) > 0.20:
                    b._drive_gripper(segment, 0.0)
                # Plan using tabletop obstacle layer (z in 0.025..0.34m) so table plane & robot upper arm never block low pushing
                traj_a = b._plan_pose(segment, a_pt, q_push, exclude=target_name, z_min=0.025, z_max=0.34)
                b._move_trajectory(segment, traj_a)
                traj_d = b._plan_pose(segment, s_pt, q_push, exclude=target_name, contact_corridor=(a_pt, s_pt), corridor_radius=0.14, z_min=0.025, z_max=0.34)
                b._move_trajectory(segment, traj_d)
                # Split long pushes (>0.14m) into smooth intermediate waypoints
                n_seg = max(1, int(math.ceil(d_leg / 0.14)))
                prev = s_pt
                for k in range(1, n_seg + 1):
                    nxt = s_pt + (e_pt - s_pt) * (k / n_seg)
                    traj_p = b._plan_pose(segment, nxt, q_push, exclude=target_name, contact_corridor=(prev, nxt), corridor_radius=0.14, z_min=0.025, z_max=0.34)
                    b._move_trajectory(segment, traj_p)
                    prev = nxt
                try:
                    traj_u = b._plan_pose(segment, up_pt, q_push, exclude=target_name, contact_corridor=(e_pt, up_pt), corridor_radius=0.14, z_min=0.025, z_max=0.34)
                    b._move_trajectory(segment, traj_u)
                except Exception:
                    pass
                return True, None

            # Try direct push first; if start pose is blocked by nearby obstacle (e.g. cabinet), fall back to 2-leg Y->X or X->Y
            strategies = [
                ('direct', [goal[:2]]),
                ('y_then_x', [np.array([center[0], goal[1]], dtype=np.float64), goal[:2]]),
                ('x_then_y', [np.array([goal[0], center[1]], dtype=np.float64), goal[:2]]),
            ]
            used_strategy = None
            strat_errors = []
            for s_name, waypoints in strategies:
                try:
                    cur_xy = center[:2].copy()
                    for wi, wp_xy in enumerate(waypoints):
                        _run_push_leg(cur_xy, wp_xy, f'{s_name}_leg{wi}')
                        # Refresh target 3D center between legs via public SAM3
                        if wi < len(waypoints) - 1:
                            _, _, fresh = b._segment_instances(_base_query(target_name), 'overview')
                            if fresh:
                                cur_xy = np.asarray(min(fresh, key=lambda x: float(np.linalg.norm(np.asarray(x['position_xyz'][:2]) - wp_xy)))['position_xyz'][:2], dtype=np.float64)
                            else:
                                cur_xy = wp_xy
                    used_strategy = s_name
                    break
                except Halt:
                    raise
                except Exception as exc:
                    strat_errors.append(f'{s_name}: {exc}')

            if used_strategy is None:
                return _finish('execute_push_transaction', dict(
                    status='failed', arm=a['arm'], target=target_name, goal_xyz=a['goal_xyz'],
                    reason='all_push_strategies_unfeasible', feasibility_feedback=strat_errors,
                ))

            # Mandatory 3-valued public verification + updated object pose relative to goal_xyz
            snap_post = e.observe()
            ver = b.verify({'all': [{'predicate': 'moved', 'object': target_name, 'min_distance_m': 0.04}]}, snap_post)
            new_xyz = None
            dist_to_goal = None
            _, _, fresh_end = b._segment_instances(_base_query(target_name), 'overview')
            if fresh_end:
                best_end = min(fresh_end, key=lambda x: float(np.linalg.norm(np.asarray(x['position_xyz'][:2]) - goal[:2])))
                new_xyz = [round(float(v), 4) for v in best_end['position_xyz']]
                dist_to_goal = round(float(np.linalg.norm(np.asarray(best_end['position_xyz'][:2]) - goal[:2])), 4)
            return _finish('execute_push_transaction', dict(
                status=ver.get('status', 'unknown'), arm=a['arm'], target=target_name,
                strategy=used_strategy, goal_xyz=a['goal_xyz'],
                new_object_xyz=new_xyz, remaining_xy_distance_to_goal_m=dist_to_goal,
                verification=ver,
            ))

        def prim_execute_learned_skill(arm, skill_id, max_steps=None):
            a = _guard('execute_learned_skill', {k: v for k, v in dict(arm=arm, skill_id=skill_id, max_steps=max_steps).items() if v is not None})
            sid = a['skill_id']
            if b.skill_library is None or b.skill_library.get(sid) is None:
                return _finish('execute_learned_skill', dict(
                    status='failed', arm=a['arm'], skill_id=sid, fast_skill_verified=False,
                    reason='skill_not_found',
                    advice='Skill not found in SkillLibrary. Use slow-brain S1 primitives instead.',
                ))

            sk = b.skill_library.get(sid)
            if sid not in b.attempted_learned_skills:
                b.attempted_learned_skills.append(sid)

            # 1. Record pre-skill public 3D baselines for target_query (strictly non-privileged SAM3!)
            target_q = sk.get('target_query') or 'black bowl'
            dest_q = sk.get('dest_query') or 'plate'
            goal_pred = sk.get('goal_predicate') or 'on'
            pre_positions = []
            try:
                _, _, pre_t_insts = b._segment_instances(target_q, 'overview')
                pre_positions = [np.asarray(it['position_xyz'], dtype=np.float64) for it in pre_t_insts]
            except Exception:
                pre_positions = []

            # 2. Load cached 20Hz neural motor policy (ACT / Diffusion)
            import torch
            model, ckpt, device = b.skill_library.load_policy(sid)
            horizon = int(ckpt['horizon'])
            state_mean = ckpt['state_mean'].astype(np.float32)
            state_std = ckpt['state_std'].astype(np.float32)
            act_min = ckpt['act_min'].astype(np.float32)
            act_span = ckpt['act_span'].astype(np.float32)
            img_sz = int(sk.get('img_size', 128))
            use_te = bool(sk.get('temporal_ensemble', ckpt.get('arch') == 'act'))
            ens_k = float(sk.get('ensemble_k', 0.05))
            exec_h = int(sk.get('exec_horizon', 8))
            step_budget = int(a.get('max_steps') or sk.get('max_steps') or 420)

            t0 = time.time()
            min_z = 9.0
            ever_closed = False
            lifted_after_close = False
            ever_reopened = False
            steps_since_reopen = 0
            consec_stall = 0
            total_stalled = 0
            prev_tcp = None
            close_xy = None
            release_xy = None
            chunk = None
            chunk_idx = 0
            history_chunks = []
            steps_executed = 0
            early_stop_reason = 'max_steps'

            try:
                for step_i in range(step_budget):
                    e.checkpoint(segment)
                    with b._obs_lock:
                        obs = b.latest_obs
                    st = obs.robot_state
                    qpos = np.asarray(st.joint_positions['primary'], dtype=np.float32)
                    grip = float(st.gripper_positions['primary'])
                    tcp = np.asarray(st.end_effector_poses['primary'].position, dtype=np.float32)
                    min_z = min(min_z, float(tcp[2]))
                    if prev_tcp is not None:
                        if float(np.linalg.norm(tcp - prev_tcp)) < 0.0008:
                            consec_stall += 1
                            total_stalled += 1
                        else:
                            consec_stall = 0
                    prev_tcp = tcp.copy()

                    # Early OOD/stall abort so Slow Brain takes over fast instead of wasting 420 steps!
                    if not ever_reopened and consec_stall >= 70 and step_i >= 90:
                        early_stop_reason = 'early_stall_abort'
                        break

                    if use_te:
                        ov = np.asarray(Image.fromarray(obs.cameras['agentview'].rgb).resize((img_sz, img_sz), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
                        wr = np.asarray(Image.fromarray(obs.cameras['robot0_eye_in_hand'].rgb).resize((img_sz, img_sz), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
                        s_vec = np.concatenate([qpos, [grip], tcp]).astype(np.float32)
                        s_norm = (s_vec - state_mean) / state_std
                        with torch.no_grad():
                            pred_norm = model.predict_chunk(
                                torch.from_numpy(ov).permute(2, 0, 1).unsqueeze(0).to(device),
                                torch.from_numpy(wr).permute(2, 0, 1).unsqueeze(0).to(device),
                                torch.from_numpy(s_norm).unsqueeze(0).to(device),
                            )[0].cpu().numpy()
                        pred_ch = (pred_norm + 1.0) * 0.5 * act_span + act_min
                        history_chunks.append((step_i, pred_ch))
                        history_chunks = [(s0, ch) for (s0, ch) in history_chunks if step_i - s0 < horizon]
                        preds = np.stack([ch[step_i - s0] for (s0, ch) in history_chunks], axis=0)
                        ages = np.asarray([step_i - s0 for (s0, _) in history_chunks], dtype=np.float32)
                        w = np.exp(-ens_k * ages)
                        w = w / w.sum()
                        act = (preds * w[:, None]).sum(axis=0)
                    else:
                        if chunk is None or chunk_idx >= exec_h:
                            ov = np.asarray(Image.fromarray(obs.cameras['agentview'].rgb).resize((img_sz, img_sz), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
                            wr = np.asarray(Image.fromarray(obs.cameras['robot0_eye_in_hand'].rgb).resize((img_sz, img_sz), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
                            s_vec = np.concatenate([qpos, [grip], tcp]).astype(np.float32)
                            s_norm = (s_vec - state_mean) / state_std
                            with torch.no_grad():
                                pred_norm = model.predict_chunk(
                                    torch.from_numpy(ov).permute(2, 0, 1).unsqueeze(0).to(device),
                                    torch.from_numpy(wr).permute(2, 0, 1).unsqueeze(0).to(device),
                                    torch.from_numpy(s_norm).unsqueeze(0).to(device),
                                )[0].cpu().numpy()
                            chunk = (pred_norm + 1.0) * 0.5 * act_span + act_min
                            chunk_idx = 0
                        act = chunk[chunk_idx]
                        chunk_idx += 1

                    q_tgt = act[:7].astype(np.float64)
                    g_cmd = 1.0 if float(act[7]) > 0.5 else 0.0

                    if g_cmd < 0.5 and not ever_closed:
                        ever_closed = True
                        close_xy = [round(float(tcp[0]), 3), round(float(tcp[1]), 3)]
                    if ever_closed and float(tcp[2]) > (min_z + 0.065):
                        lifted_after_close = True
                    if lifted_after_close and g_cmd > 0.5 and not ever_reopened:
                        ever_reopened = True
                        release_xy = [round(float(tcp[0]), 3), round(float(tcp[1]), 3)]

                    with e.cv:
                        e.checkpoint(segment)
                        e.target = q_tgt.tolist()
                        e.gripper = float(g_cmd)
                        e.motion = True
                        cur_tick = b.tick
                        while b.tick <= cur_tick:
                            e.checkpoint(segment)
                            e.cv.wait(0.02)
                    steps_executed = step_i + 1

                    if ever_reopened:
                        steps_since_reopen += 1
                        if steps_since_reopen >= 18:
                            early_stop_reason = 'released_and_settled'
                            break
            finally:
                with e.cv:
                    e.motion = False
                    b.last_action_tick = b.tick
                    b.last_goal_verification = None
                    st_tick = b.tick
                    while b.tick < st_tick + 3:
                        try:
                            e.checkpoint(segment)
                        except Exception:
                            break
                        e.cv.wait(0.03)

            # 3. Ensure gripper is open (if failed mid-hold) and arm retreats clear of camera view
            if not ever_reopened:
                try:
                    b._drive_gripper(segment, 1.0)
                except Exception:
                    pass
            try:
                with b._obs_lock:
                    cur_pose = b.latest_obs.robot_state.end_effector_poses['primary']
                cur_xyz = np.asarray(cur_pose.position, dtype=np.float64)
                if cur_xyz[2] < 0.24:
                    ret_xyz = np.array([min(0.55, max(0.38, cur_xyz[0] - 0.06)), cur_xyz[1], max(0.26, cur_xyz[2] + 0.14)], dtype=np.float64)
                    traj = b._plan_pose(segment, ret_xyz, [0.0, 1.0, 0.0, 0.0])
                    b._move_trajectory(segment, traj)
            except Exception:
                pass

            # 4. Mandatory Non-Privileged 3-Valued Public Verification Gate (ZERO GT leakage!)
            b.held_hint = None
            verified_ok = False
            verified_target = None
            verified_dest = None
            ver_result = {'status': 'failed', 'reason': 'no_public_match'}
            try:
                _, _, post_t_insts = b._segment_instances(target_q, 'overview')
                _, _, post_d_insts = b._segment_instances(dest_q, 'overview')
                # Assign standard '<query>#<idx>' keys and register into b.objects so b.verify() resolves them!
                t_pairs = [(f'{target_q}#{i}', it) for i, it in enumerate(post_t_insts)]
                d_pairs = [(f'{dest_q}#{i}', it) for i, it in enumerate(post_d_insts)]
                with b._obs_lock:
                    for k_id, it in t_pairs + d_pairs:
                        b.objects[k_id] = it
                        b.baselines.setdefault(k_id, list(it['position_xyz']))
                    if post_t_insts:
                        b.objects[target_q] = post_t_insts[0]
                        b.baselines.setdefault(target_q, list(post_t_insts[0]['position_xyz']))
                    if post_d_insts:
                        b.objects[dest_q] = post_d_insts[0]
                        b.baselines.setdefault(dest_q, list(post_d_insts[0]['position_xyz']))
                snap_post = e.observe()
                # Check top-confidence destination(s) first (avoid low-score SAM3 bowl-as-plate false positives)
                cand_dests = [(k_id, d) for k_id, d in d_pairs if float(d.get('score', 0.0)) >= 0.40] or d_pairs[:1]
                for d_key, d_it in cand_dests:
                    d_pos = np.asarray(d_it['position_xyz'], dtype=np.float64)
                    for t_key, t_it in t_pairs:
                        t_pos = np.asarray(t_it['position_xyz'], dtype=np.float64)
                        # Skip duplicate mask of the same surface (dz ~ 0) or unmoved bowls
                        if float(np.linalg.norm(t_pos[:2] - d_pos[:2])) > 0.095:
                            continue
                        moved_ok = (not pre_positions) or min(float(np.linalg.norm(t_pos[:2] - p[:2])) for p in pre_positions) > 0.07
                        if not moved_ok:
                            continue
                        ver = b.verify({'all': [{'predicate': goal_pred, 'object': t_key, 'support': d_key}, {'predicate': 'empty_gripper'}]}, snap_post)
                        if ver.get('status') == 'verified':
                            verified_ok = True
                            verified_target = t_key
                            verified_dest = d_key
                            ver_result = ver
                            break
                    if verified_ok:
                        break
            except Exception as exc:
                ver_result = {'status': 'unknown', 'error': str(exc)}

            wall_s = round(time.time() - t0, 2)
            if verified_ok:
                failure_phase = 'success'
            elif not ever_closed:
                failure_phase = 'approached_without_closing_gripper'
            elif not lifted_after_close:
                failure_phase = 'missed_grasp_or_stalled_low'
            elif not ever_reopened:
                failure_phase = 'carried_without_releasing'
            else:
                failure_phase = 'released_off_target_or_dropped'

            b.skill_library.record_runtime_outcome(
                sid,
                verified_ok=verified_ok,
                wall_sec=wall_s,
                steps=steps_executed,
                failure_phase=failure_phase,
                suite=str(b.task_meta.get('suite', '')),
                task_ref=str(b.task_meta.get('task_ref', '')),
                seed=int(b.task_meta.get('seed', -1)),
                proprio_diag=dict(
                    early_stop_reason=early_stop_reason,
                    total_stalled=total_stalled,
                    close_xy=close_xy,
                    release_xy=release_xy,
                ),
            )

            return _finish('execute_learned_skill', dict(
                status='verified' if verified_ok else 'failed',
                arm=a['arm'],
                skill_id=sid,
                fast_skill_verified=verified_ok,
                verified_target=verified_target,
                verified_dest=verified_dest,
                steps_executed=steps_executed,
                wall_sec=wall_s,
                early_stop_reason=early_stop_reason,
                failure_phase=failure_phase,
                verification=ver_result,
                advice=(
                    'Fast learned skill passed public 3-valued goal verification! Inspect overview image to confirm the requested object is on the destination, then call finish.'
                    if verified_ok else
                    f'Fast learned skill FAILED public verification ({failure_phase}, {early_stop_reason}). Do NOT retry execute_learned_skill; immediately switch to Slow-Brain S2 recovery using localize_3d + execute_grasp_transaction + execute_place_transaction!'
                ),
            ))

        return dict(
            localize_3d=prim_localize_3d,
            propose_contact=prim_propose_contact,
            look_at=prim_look_at,
            move_free=prim_move_free,
            move_compliant=prim_move_compliant,
            rotate_tool=prim_rotate_tool,
            control_ee=prim_control_ee,
            retract_safe=prim_retract_safe,
            verify_state=prim_verify_state,
            execute_grasp_transaction=prim_execute_grasp_transaction,
            execute_place_transaction=prim_execute_place_transaction,
            execute_articulated_transaction=prim_execute_articulated_transaction,
            execute_push_transaction=prim_execute_push_transaction,
            execute_learned_skill=prim_execute_learned_skill,
        )

    def close(self):
        self.closing = True
        try:
            self._flush_recorded_trajectory()
        except Exception:
            pass
        if self.evaluation and self.adapter is not None:
            self._private_score()
        if self.adapter is not None:
            try:
                self.adapter.close()
            except Exception:
                pass
            self.adapter = None
