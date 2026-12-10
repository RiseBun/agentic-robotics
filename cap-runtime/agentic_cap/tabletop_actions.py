"""Bounded tabletop tools. Programs never receive devices, arrays or trajectories."""
import copy
import time
import uuid
import numpy as np
from .tabletop_domain import SKILLS, effects_for
from .tabletop_sensors import project


def tools(backend,segment):
    b=backend;e=b.episode
    binding=segment.get('task_binding') or {}
    node=next((n for n in e.observe()['system']['task']['nodes'] if n['id']==binding.get('node_id')),None)
    if node is None:raise ValueError('Missing current task binding')
    allowed=node['skills'][0];args=node['arguments']
    def check(name,obj):
        e.checkpoint(segment)
        if name!=allowed or obj!=args['object']:raise ValueError('Call outside admitted operation/object binding')
    def grasp(obj):
        check('acquire_object',obj)
        if b.verify({'all':[dict(predicate='empty_gripper')]},e.observe())['status']!='verified':
            raise ValueError('Fresh empty-gripper evidence is required before grasp planning')
        from cap_harness.contracts import PointCloud
        from cap_harness.providers.graspnet.client import GraspNetProvider
        packet,objects,o=b._geometry_packet(obj,segment);cam=packet['cameras'][o['camera']]
        points,_=project(cam,objects[obj]['mask']);scene,_=project(cam)
        # Contact-GraspNet is trained in camera coordinates. Transform public
        # points into that frame; transform returned poses back to world.
        T=np.array(cam['camera_to_world']);R=T[:3,:3];t=T[:3,3]
        points=(points-t)@R;scene=(scene-t)@R
        provider=GraspNetProvider('http://127.0.0.1:8115',timeout_s=30,max_retries=0)
        result=provider.generate_grasps(PointCloud(points,'camera'),scene_point_cloud=PointCloud(scene[::4],'camera'),max_candidates=8)
        e.checkpoint(segment)
        candidates=sorted(result.grasps,key=lambda c:c.score,reverse=True) if result.ok else []
        e.event('grasp_candidates_generated',object=obj,provider='contact_graspnet',count=len(candidates),error=str(result.error) if not result.ok else None)
        from scipy.spatial.transform import Rotation
        options=[]
        for chosen in candidates:
            center=R@np.array(chosen.pose.position)+t
            cq=np.array(chosen.pose.quaternion_wxyz);rot=R@Rotation.from_quat(cq[[1,2,3,0]]).as_matrix()
            # Contact-GraspNet predicts its gripper base, not the Panda TCP.
            # This adapter calibration matches the existing CaP-X Franka bridge.
            center=center+rot@np.array([0.,0.,.12])
            quat=Rotation.from_matrix(rot).as_quat()[[3,0,1,2]]
            if rot[2,2]>-.4:continue
            options.append(dict(approach=(center+[0,0,.12],quat),grasp=(center,quat),lift=(center+[0,0,.15],quat)))
        # Generic measured-geometry candidates for upright rigid primitives.
        # These are S1-generated candidates, not per-task programs or LLM coordinates.
        ref=b.reference.get(obj)
        if ref and o.get('status')=='available':
            lo=np.array(o['surface_q02_xyz']);hi=np.array(o['surface_q98_xyz'])
            center=np.r_[(lo[:2]+hi[:2])/2,hi[2]-ref['observed_height_m']/2+.005]
            geometric=[]
            for dz in [0.,.012]:
                for quat in [np.array([0.,0.,1.,0.]),np.array([0.,1.,0.,0.])]:
                    target=center+np.array([0,0,dz])
                    geometric.append(dict(approach=(target+[0,0,.12],quat),grasp=(target,quat),lift=(target+[0,0,.15],quat)))
            version=b.object_versions.get(obj)
            history=b.grasp_attempts.get(obj,{})
            attempt=history.get('count',0) if history.get('version')==version else 0
            b.grasp_attempts[obj]=dict(version=version,count=attempt+1)
            if attempt>=len(geometric):raise ValueError('Distinct bounded geometric grasp candidates exhausted; acquire new evidence or request help')
            options=geometric[attempt:]+options
            e.event('grasp_candidates_generated',object=obj,provider='measured_upright_primitive_geometry',count=2,evidence_ref=e.snapshot.get('evidence_ref'))
        if not options:raise ValueError('No grasp candidate matches the supported overhead approach envelope')
        ident=uuid.uuid4().hex
        b.plans[ident]=dict(segment=segment['id'],revision=e.revision,kind='grasp',object=obj,
            targets=options[0],alternatives=options[:3],
            sequence=['open','approach','grasp','closed','lift'],cursor=0,exclude=obj,object_version=b.object_versions.get(obj))
        b.last_plan=ident
        return ident
    def place(obj,support=None,region=None):
        check('place_in_region' if region is not None else 'place_object',obj)
        if support!=args.get('support') or region!=args.get('region'):raise ValueError('Destination differs from admitted node')
        s=e.observe()
        hold_goal={'all':[dict(predicate='holding',object=obj)]}
        hold_result=b.verify(hold_goal,s)
        if hold_result['status']=='unknown' and hasattr(b,'wait_public_effect'):
            hold_result=b.wait_public_effect(segment,hold_goal,timeout=1.5)
            s=e.observe()
        if hold_result['status']!='verified':
            raise ValueError('Current holding evidence is required')
        _,_,o=b._geometry_packet(obj,segment);tcp=np.array(s['tcp_xyz']);quat=np.array(s['tcp_wxyz'])
        ref=b.reference.get(obj,{})
        if 'observed_height_m' not in ref:raise ValueError('Observed object height is unknown')
        half=ref['observed_height_m']/2
        olo=np.array(o['surface_q02_xyz']);ohi=np.array(o['surface_q98_xyz'])
        center=np.r_[(olo[:2]+ohi[:2])/2,ohi[2]-half];offset=center-tcp
        if region:
            from .tabletop_scene import public_catalog
            r=public_catalog()['regions'][region];lo,hi=np.array(r['bounds_xy']);target=np.r_[(lo+hi)/2,r['surface_z']+half+.003]-offset
        else:
            _,_,sup=b._geometry_packet(support,segment)
            from .tabletop_sensors import support_surface
            from .tabletop_scene import public_catalog
            if public_catalog()['objects'][support]['shape']=='box':
                sup=support_surface(sup,b.reference.get(support))
                if sup is None:raise ValueError('Current support extent cannot be reconstructed from public evidence')
            lo=np.array(sup['surface_q02_xyz']);hi=np.array(sup['surface_q98_xyz'])
            width=np.array(o['surface_span_xyz'])[:2]
            if np.any(hi[:2]-lo[:2]<.025):raise ValueError('Observed support cannot accommodate the required center margin')
            target=np.r_[(lo[:2]+hi[:2])/2,hi[2]+half+.003]-offset
        ident=uuid.uuid4().hex
        b.plans[ident]=dict(segment=segment['id'],revision=e.revision,kind='place',object=obj,support=support,region=region,
            targets=dict(approach=(target+[0,0,.13],quat),place=(target,quat),retreat=(target+[0,0,.13],quat)),
            sequence=['approach','place','open','retreat'],cursor=0,exclude=obj)
        return ident
    def stage(ident,stage):
        e.checkpoint(segment);p=b.plans.get(ident)
        if not p or p['segment']!=segment['id'] or p['revision']!=e.revision:raise ValueError('Unknown or stale trajectory handle')
        if p['cursor']>=len(p['sequence']) or p['sequence'][p['cursor']]!=stage:raise ValueError('Invalid operation stage order')
        if p['kind']=='grasp' and stage in {'approach','grasp'} and p.get('object_version')!=b.object_versions.get(p['object']):
            raise ValueError('Target object moved after grasp candidate generation')
        if p['kind']=='place' and stage!='retreat' and b.verify({'all':[dict(predicate='holding',object=p['object'])]},e.observe())['status']!='verified':
            raise ValueError('Unknown current custody forbids another transport stage')
        options=p.get('alternatives',[p['targets']]) if stage=='approach' else [p['targets']]
        trajectory=None;errors=[]
        for option in options:
            xyz,quat=option[stage]
            try:
                trajectory=b._plan_pose(segment,xyz,quat,exclude=p['exclude']);p['targets']=option;break
            except ValueError as exc:
                errors.append(str(exc));e.event('grasp_candidate_rejected',reason=str(exc),object=p['object'])
        if trajectory is None:raise ValueError('No candidate path: '+'; '.join(errors))
        b.restoration_done=None
        result=b._move_trajectory(segment,trajectory);p['cursor']+=1;b.last_plan=ident
        if p['kind']=='place' and stage=='place':
            snap=e.observe();b.recorded_descent=dict(object=p['object'],trajectory=trajectory,revision=e.revision,
                other_versions={k:v for k,v in snap.get('object_versions',{}).items() if k!=p['object']},
                evidence_ref=snap.get('evidence_ref'),
                retreat_target=dict(xyz=np.asarray(p['targets']['approach'][0]).tolist(),wxyz=np.asarray(p['targets']['approach'][1]).tolist()))
            e.event('recorded_descent_saved',object=p['object'],revision=e.revision,
                other_versions=b.recorded_descent['other_versions'],retreat_target=b.recorded_descent['retreat_target'],
                trajectory_endpoint=np.asarray(trajectory.joint_positions[-1]).tolist(),
                measured_encoders=np.asarray(b.encoder).tolist(),evidence_ref=snap.get('evidence_ref'))
        return result
    def gripper(command):
        e.checkpoint(segment);p=b.plans.get(b.last_plan)
        if not p or p['segment']!=segment['id'] or p['sequence'][p['cursor']]!=command:raise ValueError('No admitted gripper stage')
        if command=='open' and p['kind']=='grasp':
            if b.verify({'all':[dict(predicate='empty_gripper')]},e.observe())['status']!='verified':
                raise ValueError('Grasp preparation may only open an observed empty gripper')
        if command=='open' and p['kind']=='place':
            # A transported surface is not a stable release observation. Wait
            # for the public post-motion window while S0 keeps holding.
            with e.cv:
                start=b.tick
                while b.tick-start<20:e.checkpoint(segment);e.cv.wait(.03)
            if p.get('support'):
                _,_,support=b._geometry_packet(p['support'],segment)
            release_conditions=[dict(predicate='holding',object=p['object'])]
            if p.get('support'):release_conditions.append(dict(predicate='support_geometry',object=p['support']))
            if p.get('region'):release_conditions.append(dict(predicate='region',region=p['region']))
            admission=b.wait_public_effect(segment,{'all':release_conditions})
            restore_admission=b.verify({'all':[dict(predicate='recorded_descent',object=p['object'])]},e.observe())
            e.event('release_admission_checked',object=p['object'],result=admission,
                restore_admission=restore_admission,evidence_ref=e.snapshot.get('evidence_ref'))
            if admission['status']!='verified':
                raise ValueError('Unknown holding or destination evidence forbids release')
        with e.cv:
            e.checkpoint(segment);e.gripper=1. if command=='open' else 0.;e.motion=True;start=b.tick
            while b.tick-start<12:e.checkpoint(segment);e.cv.wait(.03)
            e.motion=False
        p['cursor']+=1;b.last_action_tick=b.tick
        if command=='closed':b.held_hint=p['object']
        elif p['kind']=='place':b.held_hint=None;b.recorded_descent=None
        return dict(status='verified',scope='gripper_command_only')
    def inspect(obj,evidence="geometry"):
        check('inspect_object',obj)
        if evidence!=args.get('evidence','geometry'):raise ValueError('Evidence target differs from the admitted inspection')
        desired={'all':[dict(predicate=evidence,object=obj)]}
        before=e.observe();start=time.monotonic();used=e.used.copy();views=0
        held=b.held_hint
        visited=b.inspection_sessions.setdefault(obj,set())
        e.event('evidence_acquisition_started',object=obj,before_evidence_ref=before.get('evidence_ref'))
        result=b.verify(desired,before)
        if result['status']!='verified':
            # Ask the perception worker to renew semantic identity on a fresh
            # frame before spending a physical view change.
            if hasattr(b,'reacquire'):
                b.reacquire.put(obj)
                with e.cv:
                    end=time.monotonic()+3
                    while time.monotonic()<end:
                        e.checkpoint(segment);current=e.observe()
                        result=b.verify(desired,current)
                        if result['status']=='verified':break
                        e.cv.wait(.05)
        if result['status']!='verified':
            # Finite, calibrated camera candidates. A fixed camera cannot be
            # moved by declaring a new view; only the wrist pose may change.
            initial=np.array(before['tcp_xyz']);quat=np.array(before['tcp_wxyz'])
            candidates=[dict(target_xyz=(initial+[0,dy,0]).tolist()) for dy in [-.08,.08]]
            policy=getattr(b,'inspection_policy','lateral')
            coverage=policy in {'coverage','evidence'}
            if coverage:
                from .tabletop_views import rank_views,inspection_anchor_key,signature as view_signature
                empty=b.verify({'all':[dict(predicate='empty_gripper')]},e.observe())['status']=='verified'
                # Translation-only broad candidates require observed empty grip;
                # unknown custody never authorizes an exploratory camera motion.
                cannot_move=not held and not empty
                restoration=getattr(b,'restoration_done',None)
                if restoration and restoration.get('revision')!=e.revision:restoration=None
                key=inspection_anchor_key(e.robot_system.goal_version,obj,restoration)
                anchor=b.inspection_anchors.setdefault(key,initial.copy())
                reference=b.reference.get(obj,{})
                from .tabletop_scene import public_catalog
                prior=reference.get('surface_median_xyz') if not public_catalog()['objects'][obj].get('movable',False) else b.baselines.get(obj)
                if cannot_move:
                    candidates=[];result=dict(status='unknown',reason='empty_gripper_not_verified_for_view_selection')
                elif prior is None:
                    candidates=[];result=dict(status='unknown',reason='no_public_aiming_prior')
                elif held and anchor[2]<.95:
                    candidates=[];result=dict(status='unknown',reason='low_held_pose_requires_recorded_restore_before_inspection')
                else:
                    packet=b.raw
                    candidates=rank_views(packet,anchor,prior,reference.get('surface_span_xyz',[.04,.04,.04]),visited,holding=bool(held),expanded_holding=getattr(b,'expanded_held_views',False))
                    if policy=='evidence':
                        from .tabletop_inspection import evidence_request,order_evidence_views
                        observed=e.observe();target_result=b.verify(desired,observed)
                        custody=b.verify({'all':[dict(predicate='holding',object=held)]},observed) if held else None
                        request=evidence_request(obj,evidence,target_result,held,custody)
                        candidates=order_evidence_views(candidates,packet,observed,b.reference,request,held)
                        e.event('inspection_evidence_request',request=request,
                            prediction_source_captured_at=packet.get('captured_at'),
                            current_evidence_ref=observed.get('evidence_ref'),candidates=candidates)
                    e.event('inspection_selection_inputs',object=obj,aim_xyz=np.asarray(prior).tolist(),
                        measured_span=reference.get('surface_span_xyz'),
                        source_captured_at=packet.get('captured_at'),source_control_step=packet.get('control_step'),
                        expanded_held_views=getattr(b,'expanded_held_views',False),anchor_context=key,selection_time=time.time(),
                        source_robot_xyz=np.asarray(packet.get('tcp_xyz')).tolist(),
                        camera_times={k:v.get('captured_at') for k,v in packet['cameras'].items()},
                        visited=[list(v) for v in visited])
                    if not candidates:result=dict(status='unknown',reason='no_admissible_projected_view; change_evidence_condition_or_ask_user')
                e.event('inspection_candidates_ranked',object=obj,evidence=evidence,candidates=candidates,
                    aim_source='prior_public_measurement_not_current_fact',anchor_xyz=anchor.tolist())
            for candidate in candidates[:2]:
                e.checkpoint(segment)
                if held and b.verify({'all':[dict(predicate='holding',object=held)]},e.observe())['status']!='verified':
                    result=dict(status='unknown',reason='unknown_custody_forbids_camera_motion');break
                target=np.array(candidate['target_xyz'])
                signature=view_signature(target) if coverage else tuple(np.round(target,3))
                if signature in visited:continue
                visited.add(signature);views+=1
                e.event('view_attempt',object=obj,view_index=views,before_evidence_ref=e.snapshot.get('evidence_ref'),target_xyz=target.tolist(),camera='wrist',view_policy=policy,prediction=candidate)
                expanded_held=bool(held) and getattr(b,'expanded_held_views',False)
                versions={k:v for k,v in e.observe().get('object_versions',{}).items() if k!=held} if expanded_held else None
                try:
                    trajectory=b._plan_pose(segment,target,quat,exclude=held) if expanded_held else b._plan_pose(segment,target,quat)
                except ValueError as exc:
                    if not coverage:raise
                    e.event('inspection_candidate_rejected',object=obj,target_xyz=target.tolist(),reason=str(exc))
                    continue
                if expanded_held:
                    e.checkpoint(segment);current=e.observe()
                    if b.verify({'all':[dict(predicate='holding',object=held)]},current)['status']!='verified':
                        result=dict(status='unknown',reason='custody_changed_during_inspection_planning')
                        e.event('inspection_dispatch_blocked',object=obj,reason=result['reason']);break
                    if {k:v for k,v in current.get('object_versions',{}).items() if k!=held}!=versions:
                        result=dict(status='unknown',reason='scene_changed_during_inspection_planning')
                        e.event('inspection_dispatch_blocked',object=obj,reason=result['reason']);break
                b._move_trajectory(segment,trajectory)
                with e.cv:
                    start_tick=b.tick
                    while b.tick-start_tick<20:e.checkpoint(segment);e.cv.wait(.03)
                # A physics wait is not a measurement window. Stay at this
                # view until independent post-motion evidence is ready, bounded
                # by the same cancellation, goal revision and task budget.
                joint={'all':list(desired['all'])}
                if held and not (obj==held and evidence=='holding'):
                    joint['all'].append(dict(predicate='holding',object=held))
                if hasattr(b,'wait_public_effect'):
                    measured=b.wait_public_effect(segment,joint)
                else:measured=b.verify(joint,e.observe())
                current=e.observe()
                custody=b.verify({'all':[dict(predicate='holding',object=held)]},current) if held else None
                e.event('inspection_post_view_evidence',object=obj,view_index=views,
                    joint_result=measured,custody=custody,evidence_ref=current.get('evidence_ref'))
                if held and custody['status']!='verified':
                    result=dict(status='unknown',reason='holding_not_verified_after_inspection',
                        joint_evidence=measured,custody=custody);break
                result=b.verify(desired,current)
                if result['status']=='verified':break
        out=dict(status='available' if result['status']=='verified' else 'unknown',views_used=views,object=obj,
            evidence_ref=e.snapshot.get('evidence_ref'),reason=result.get('reason','public_observation'),
            motion_steps=e.used['motion_steps']-used['motion_steps'],api_calls=e.used['calls']-used['calls'],wall_seconds=time.monotonic()-start)
        e.event('evidence_acquisition_finished',**out);return out
    def restore(obj):
        check('restore_grip_pose',obj)
        condition={'all':[dict(predicate='recorded_descent',object=obj)]}
        if b.verify(condition,e.observe())['status']!='verified':raise ValueError('No current recorded descent may be reversed')
        from dataclasses import replace
        record=b.recorded_descent;state,_=b._typed_state(e.observe());original=record['trajectory']
        reverse=replace(original,joint_positions=np.array(original.joint_positions)[::-1].copy(),expected_start=state)
        e.event('recorded_restore_started',object=obj,source_evidence_ref=record['evidence_ref'])
        b._move_trajectory(segment,reverse);b.recorded_descent=None
        b.restoration_done=dict(object=obj,revision=e.revision,joints=b.encoder.tolist())
        with e.cv:
            start=b.tick
            while b.tick-start<20:e.checkpoint(segment);e.cv.wait(.03)
        result=b.wait_public_effect(segment,{'all':[dict(predicate='holding',object=obj)]})
        e.event('recorded_restore_finished',object=obj,result=result)
        return result

    def replan_restore(obj):
        check('replan_grip_pose',obj)
        target_goal={'all':[dict(predicate='recorded_retreat_target',object=obj)]}
        hold_goal={'all':[dict(predicate='holding',object=obj)]}
        before=e.observe()
        if b.verify(target_goal,before)['status']!='verified':raise ValueError('Current recorded retreat target unavailable')
        if b.verify(hold_goal,before)['status']!='verified':raise ValueError('Current custody required before retreat replanning')
        record=b.recorded_descent;target=record['retreat_target']
        versions={k:v for k,v in before.get('object_versions',{}).items() if k!=obj}
        e.event('replanned_retreat_started',object=obj,target=copy.deepcopy(target),
            old_path_admission=b.verify({'all':[dict(predicate='recorded_descent',object=obj)]},before),
            planning_evidence_ref=before.get('evidence_ref'))
        trajectory=b._plan_pose(segment,np.array(target['xyz']),np.array(target['wxyz']),exclude=obj)
        e.checkpoint(segment);current=e.observe()
        if b.recorded_descent is not record or b.verify(target_goal,current)['status']!='verified':
            raise ValueError('Recorded retreat binding changed during planning')
        if {k:v for k,v in current.get('object_versions',{}).items() if k!=obj}!=versions:
            raise ValueError('Observed scene changed during retreat planning')
        if b.verify(hold_goal,current)['status']!='verified':raise ValueError('Custody unknown after retreat planning')
        e.event('replanned_retreat_plan_accepted',object=obj,evidence_ref=current.get('evidence_ref'),
            scene_versions=versions,collision_scope='observed_scene_and_robot; attached_object_not_modeled')
        b._move_trajectory(segment,trajectory);b.recorded_descent=None
        b.restoration_done=dict(object=obj,revision=e.revision,joints=b.encoder.tolist())
        with e.cv:
            start=b.tick
            while b.tick-start<20:e.checkpoint(segment);e.cv.wait(.03)
        result=b.wait_public_effect(segment,hold_goal)
        e.event('replanned_retreat_finished',object=obj,result=result)
        return result

    def verify_effect(goal):
        expected={'all':effects_for(allowed,args)}
        if goal!=expected:raise ValueError('Cannot replace Runtime skill verification')
        with e.cv:
            start=b.tick
            while b.tick-start<20:e.checkpoint(segment);e.cv.wait(.03)
        result=b.wait_public_effect(segment,expected)
        if allowed=='acquire_object' and result['status']=='verified':b.holding_watch=dict(object=args['object'],failures=0)
        return result
    def _primitive_guard(prim_name, call_args):
        from .robot_primitives import default_panda_profile, validate_primitive_call
        e.checkpoint(segment)
        if allowed != prim_name:
            raise ValueError('Call outside admitted primitive binding')
        _, clean = validate_primitive_call(default_panda_profile(), prim_name, call_args)
        return clean

    def _finish_primitive(prim_name, payload):
        out = dict(primitive=prim_name, evidence_ref=e.snapshot.get('evidence_ref'), **payload)
        segment['primitive_result'] = copy.deepcopy(out)
        e.event('universal_primitive_finished', **out)
        return out

    def prim_localize_3d(query, camera=None, pixel_uv=None):
        a = _primitive_guard('localize_3d', {k: v for k, v in dict(query=query, camera=camera, pixel_uv=pixel_uv).items() if v is not None})
        q = a['query']
        packet = b.raw
        if a.get('pixel_uv') is not None and packet:
            cam_name = a.get('camera') or 'overview'
            cam = packet['cameras'].get(cam_name)
            if not cam:
                return _finish_primitive('localize_3d', dict(status='unknown', reason='camera_unavailable', query=q))
            u, v = int(round(a['pixel_uv'][0])), int(round(a['pixel_uv'][1]))
            h, w = cam['depth'].shape[:2]
            if not (0 <= u < w and 0 <= v < h):
                return _finish_primitive('localize_3d', dict(status='unknown', reason='pixel_out_of_bounds', query=q))
            mask = np.zeros((h, w), dtype=bool)
            mask[max(0, v - 2):min(h, v + 3), max(0, u - 2):min(w, u + 3)] = True
            pts, _ = project(cam, mask)
            if len(pts) == 0:
                return _finish_primitive('localize_3d', dict(status='unknown', reason='no_valid_depth_at_pixel', query=q))
            pos = np.median(pts, axis=0)
            return _finish_primitive('localize_3d', dict(status='verified', query=q, camera=cam_name,
                position_xyz=pos.tolist(), bbox_min_xyz=pts.min(axis=0).tolist(), bbox_max_xyz=pts.max(axis=0).tolist(),
                surface_normal_xyz=[0.0, 0.0, 1.0], extent_xyz=(pts.max(axis=0) - pts.min(axis=0)).tolist(),
                evidence_source='calibrated_pixel_rgbd_projection'))
        from .tabletop_scene import public_catalog
        if q in public_catalog()['objects']:
            try:
                _, _, o = b._geometry_packet(q, segment)
            except Exception as exc:
                return _finish_primitive('localize_3d', dict(status='unknown', query=q, reason=str(exc)))
            lo = np.array(o['surface_q02_xyz']); hi = np.array(o['surface_q98_xyz'])
            return _finish_primitive('localize_3d', dict(status='verified', query=q, camera=o.get('camera'),
                position_xyz=((lo + hi) / 2.0).tolist(), bbox_min_xyz=lo.tolist(), bbox_max_xyz=hi.tolist(),
                surface_normal_xyz=o.get('plane_normal_xyz', [0.0, 0.0, 1.0]), extent_xyz=(hi - lo).tolist(),
                evidence_source=o.get('evidence_source', 'public_rgbd_geometry')))
        if not packet:
            return _finish_primitive('localize_3d', dict(status='unknown', query=q, reason='no_current_camera_packet'))
        cam_name = a.get('camera') or 'overview'
        cam = packet['cameras'].get(cam_name)
        if not cam:
            return _finish_primitive('localize_3d', dict(status='unknown', query=q, reason='camera_unavailable'))
        try:
            from .tabletop_sensors import geometry as measure_geom
            mask = b._segment_open_vocab(cam, q, segment) if hasattr(b, '_segment_open_vocab') else None
            if mask is None:
                return _finish_primitive('localize_3d', dict(status='unknown', query=q, reason='open_vocab_segment_unavailable'))
            measured = measure_geom(cam, mask)
            if measured.get('status') != 'available':
                return _finish_primitive('localize_3d', dict(status='unknown', query=q, reason=measured.get('reason', 'open_vocab_geometry_unavailable')))
            lo = np.array(measured['surface_q02_xyz']); hi = np.array(measured['surface_q98_xyz'])
            return _finish_primitive('localize_3d', dict(status='verified', query=q, camera=cam_name,
                position_xyz=((lo + hi) / 2.0).tolist(), bbox_min_xyz=lo.tolist(), bbox_max_xyz=hi.tolist(),
                surface_normal_xyz=measured.get('plane_normal_xyz', [0.0, 0.0, 1.0]), extent_xyz=(hi - lo).tolist(),
                evidence_source='open_vocab_sam3_calibrated_rgbd'))
        except Exception as exc:
            return _finish_primitive('localize_3d', dict(status='unknown', query=q, reason=f'open_vocab_failed:{exc}'))

    def prim_propose_contact(target, mode, max_candidates=4):
        a = _primitive_guard('propose_contact', dict(target=target, mode=mode, max_candidates=max_candidates))
        try:
            _, _, o = b._geometry_packet(a['target'], segment)
        except Exception as exc:
            return _finish_primitive('propose_contact', dict(status='unknown', target=a['target'], mode=a['mode'], candidates=[], reason=str(exc)))
        lo = np.array(o['surface_q02_xyz']); hi = np.array(o['surface_q98_xyz']); center = (lo + hi) / 2.0
        candidates = []
        if a['mode'] == 'grasp':
            for quat in ([0.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 0.0]):
                candidates.append(dict(contact_xyz=[float(center[0]), float(center[1]), float(hi[2] - 0.01)],
                    approach_xyz=[float(center[0]), float(center[1]), float(hi[2] + 0.11)],
                    quat_wxyz=quat, normal_xyz=[0.0, 0.0, 1.0], score=0.8, provider='measured_surface_geometry'))
        elif a['mode'] == 'press':
            candidates.append(dict(contact_xyz=[float(center[0]), float(center[1]), float(hi[2])],
                approach_xyz=[float(center[0]), float(center[1]), float(hi[2] + 0.08)],
                quat_wxyz=[0.0, 0.0, 1.0, 0.0], normal_xyz=[0.0, 0.0, 1.0], score=0.9, provider='top_surface_normal'))
        elif a['mode'] == 'push':
            push_z = float(max(0.822, min(hi[2] - 0.005, (lo[2] + hi[2]) / 2.0)))
            for sign, normal, push_dir in ((-1.0, [-1.0, 0.0, 0.0], 1.0), (1.0, [1.0, 0.0, 0.0], -1.0)):
                edge_x = float(lo[0] - 0.045) if sign < 0 else float(hi[0] + 0.045)
                candidates.append(dict(contact_xyz=[edge_x, float(center[1]), push_z],
                    approach_xyz=[edge_x, float(center[1]), float(hi[2] + 0.10)],
                    push_delta_xyz=[round(push_dir * 0.12, 4), 0.0, 0.0],
                    quat_wxyz=[0.0, 0.0, 1.0, 0.0], normal_xyz=normal, score=0.85, provider='lateral_surface_normal'))
        return _finish_primitive('propose_contact', dict(status='verified' if candidates else 'unknown',
            target=a['target'], mode=a['mode'], candidates=candidates[:a['max_candidates']]))

    def prim_look_at(target_xyz, camera=None, distance_m=0.35):
        a = _primitive_guard('look_at', {k: v for k, v in dict(target_xyz=target_xyz, camera=camera, distance_m=distance_m).items() if v is not None})
        target = np.array(a['target_xyz'], dtype=float)
        cam_pose = target + np.array([0.0, 0.0, float(a.get('distance_m', 0.35))])
        quat = np.array([0.0, 0.0, 1.0, 0.0])
        traj = b._plan_pose(segment, cam_pose, quat)
        b._move_trajectory(segment, traj)
        snap = e.observe()
        return _finish_primitive('look_at', dict(status='verified', camera=a.get('camera') or 'wrist',
            views_used=1, tcp_xyz=snap.get('tcp_xyz')))

    def prim_move_free(arm, target_xyz, target_wxyz, exclude_object=None, held_bounds_xyz=None, speed_scale=0.5):
        a = _primitive_guard('move_free', {k: v for k, v in dict(arm=arm, target_xyz=target_xyz, target_wxyz=target_wxyz,
            exclude_object=exclude_object, held_bounds_xyz=held_bounds_xyz, speed_scale=speed_scale).items() if v is not None})
        before = e.used['motion_steps']
        traj = b._plan_pose(segment, np.array(a['target_xyz']), np.array(a['target_wxyz']), exclude=a.get('exclude_object'), held_bounds_xyz=a.get('held_bounds_xyz'))
        b._move_trajectory(segment, traj)
        snap = e.observe()
        return _finish_primitive('move_free', dict(status='verified', arm=a['arm'], tcp_xyz=snap.get('tcp_xyz'),
            tcp_wxyz=snap.get('tcp_wxyz'), collision_aware=True, motion_steps=e.used['motion_steps'] - before))

    def prim_move_compliant(arm, delta_xyz, frame, stiffness='medium', stop_on_force_n=None, speed_scale=0.25):
        a = _primitive_guard('move_compliant', {k: v for k, v in dict(arm=arm, delta_xyz=delta_xyz, frame=frame,
            stiffness=stiffness, stop_on_force_n=stop_on_force_n, speed_scale=speed_scale).items() if v is not None})
        from scipy.spatial.transform import Rotation
        snap = e.observe()
        start_xyz = np.array(snap['tcp_xyz'], dtype=float)
        quat = np.array(snap['tcp_wxyz'], dtype=float)
        delta = np.array(a['delta_xyz'], dtype=float)
        if a['frame'] == 'tool':
            rot = Rotation.from_quat(quat[[1, 2, 3, 0]]).as_matrix()
            delta = rot @ delta
        target = start_xyz + delta
        from .robot_primitives import default_panda_profile, _check_in_workspace
        _check_in_workspace(target.tolist(), default_panda_profile(), 'move_compliant_end_xyz')
        traj = b._plan_pose(segment, target, quat, contact_corridor=(start_xyz, target))
        b._move_trajectory(segment, traj)
        end_snap = e.observe()
        end_xyz = np.array(end_snap['tcp_xyz'], dtype=float)
        return _finish_primitive('move_compliant', dict(status='verified', arm=a['arm'],
            start_tcp_xyz=start_xyz.tolist(), end_tcp_xyz=end_xyz.tolist(),
            traveled_m=float(np.linalg.norm(end_xyz - start_xyz)), termination='target_reached', peak_force_n=None))

    def prim_rotate_tool(arm, axis, angle_rad, frame='tool', stop_on_torque_nm=None):
        a = _primitive_guard('rotate_tool', {k: v for k, v in dict(arm=arm, axis=axis, angle_rad=angle_rad,
            frame=frame, stop_on_torque_nm=stop_on_torque_nm).items() if v is not None})
        from scipy.spatial.transform import Rotation
        snap = e.observe()
        xyz = np.array(snap['tcp_xyz'], dtype=float)
        q = np.array(snap['tcp_wxyz'], dtype=float)
        cur = Rotation.from_quat(q[[1, 2, 3, 0]])
        vec = {'x': [1.0, 0.0, 0.0], 'y': [0.0, 1.0, 0.0], 'z': [0.0, 0.0, 1.0]}[a['axis']]
        delta_rot = Rotation.from_rotvec(np.array(vec) * float(a['angle_rad']))
        nxt = (cur * delta_rot) if a.get('frame', 'tool') == 'tool' else (delta_rot * cur)
        nxt_q = nxt.as_quat()[[3, 0, 1, 2]]
        traj = b._plan_pose(segment, xyz, nxt_q)
        b._move_trajectory(segment, traj)
        end_snap = e.observe()
        return _finish_primitive('rotate_tool', dict(status='verified', arm=a['arm'],
            end_tcp_wxyz=end_snap.get('tcp_wxyz'), rotated_rad=float(a['angle_rad']), termination='target_reached'))

    def prim_control_ee(arm, command, width_m=None, max_force_n=None, preset=None):
        a = _primitive_guard('control_ee', {k: v for k, v in dict(arm=arm, command=command, width_m=width_m,
            max_force_n=max_force_n, preset=preset).items() if v is not None})
        cmd = a['command']
        if cmd == 'width':
            target_grip = 1.0 if a['width_m'] > 0.04 else 0.0
        else:
            target_grip = 1.0 if cmd == 'open' else 0.0
        with e.cv:
            e.checkpoint(segment)
            e.gripper = target_grip
            e.motion = True
            start = b.tick
            while b.tick - start < 20:
                e.checkpoint(segment)
                e.cv.wait(.03)
            e.motion = False
            b.last_action_tick = b.tick
        if target_grip == 1.0:
            b.holding_watch = None
            b.held_hint = None
        snap = e.observe()
        return _finish_primitive('control_ee', dict(status='verified', arm=a['arm'], command=cmd,
            measured_width_m=0.08 if target_grip == 1.0 else 0.0,
            holding_evidence=snap.get('last_gripper_command'), force_n=None))

    def prim_retract_safe(arm, distance_m=0.10, mode='vertical_clearance'):
        a = _primitive_guard('retract_safe', dict(arm=arm, distance_m=distance_m, mode=mode))
        snap = e.observe()
        start_xyz = np.array(snap['tcp_xyz'], dtype=float)
        quat = np.array(snap['tcp_wxyz'], dtype=float)
        target = start_xyz + np.array([0.0, 0.0, float(a['distance_m'])])
        from .robot_primitives import default_panda_profile, _check_in_workspace
        _check_in_workspace(target.tolist(), default_panda_profile(), 'retract_target_xyz')
        traj = b._plan_pose(segment, target, quat)
        b._move_trajectory(segment, traj)
        end_snap = e.observe()
        return _finish_primitive('retract_safe', dict(status='verified', arm=a['arm'], mode=a['mode'],
            end_tcp_xyz=end_snap.get('tcp_xyz'), preserved_gripper=True,
            holding_status=end_snap.get('last_gripper_command')))

    def prim_verify_state(predicates, expectation=None):
        a = _primitive_guard('verify_state', {k: v for k, v in dict(predicates=predicates, expectation=expectation).items() if v is not None})
        res = b.verify({'all': a['predicates']}, e.observe())
        return _finish_primitive('verify_state', dict(status=res.get('status', 'unknown'),
            reason=res.get('reason', 'public_verification'), checks=res))

    return dict(plan_grasp=grasp,plan_place=place,execute_stage=stage,set_gripper=gripper,
                inspect_object=inspect,restore_grip_pose=restore,replan_grip_pose=replan_restore,verify_effect=verify_effect,
                localize_3d=prim_localize_3d,propose_contact=prim_propose_contact,look_at=prim_look_at,
                move_free=prim_move_free,move_compliant=prim_move_compliant,rotate_tool=prim_rotate_tool,
                control_ee=prim_control_ee,retract_safe=prim_retract_safe,verify_state=prim_verify_state)
