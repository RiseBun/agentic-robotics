"""Protocol fixture ONLY. Synthetic outcomes are never physical evaluation."""
import time
from .fixture import FixtureBackend
from .tabletop_domain import digest
from .tabletop_scene import public_catalog


class TabletopFixtureBackend(FixtureBackend):
    def __init__(self,episode):
        super().__init__(episode);self.relations={};self.regions={};self.plans={};self.pending=None
        self.versions={k:0 for k in public_catalog()['objects']};self.restore_after_view=True;self.views=0
        self.missed=False;self.recorded_descent=None;self.restored=None;self.refuse_release=False

    def capability_health(self):return dict(motion_planner=dict(status='fixture_only',collision_aware=False))

    def capture(self):
        s=super().capture();s.update(captured_at=time.time(),control_step=self.ticks,
            evidence_ref=f'fixture-{self.ticks}',simulation_time=self.sim_time(),object_versions=self.versions.copy(),
            catalog=public_catalog(),fixture_only=True)
        return s

    def verify(self,goal,snapshot):
        results=[]
        for c in goal['all']:
            pred=c['predicate'];obj=c.get('object')
            if pred=='restored_pose':ok=self.restored==obj
            elif pred=='recorded_descent':ok=self.recorded_descent==obj
            elif pred=='region':ok=True
            elif self.occluded:results.append('unknown');continue
            elif pred in {'visible','geometry','accessible','support_geometry'}:ok=True
            elif pred=='holding':ok=self.held==obj
            elif pred=='on':ok=self.relations.get(obj)==c['support']
            elif pred=='in_region':ok=self.regions.get(obj)==c['region']
            elif pred=='empty_gripper':ok=self.held is None
            else:results.append('unknown');continue
            results.append('verified' if ok else 'failed')
        return dict(status='failed' if 'failed' in results else 'unknown' if 'unknown' in results else 'verified',
                    reason='synthetic_protocol_assertion_only')

    def tools(self,segment):
        wait=super().tools(segment)['wait_motion'];e=self.episode
        def plan_grasp(obj):
            if self.held is not None:raise ValueError('Gripper is occupied')
            if self.occluded:return dict(status='unknown',reason='missing_geometry')
            ident=digest(dict(segment=segment['id'],object=obj,kind='grasp'))
            self.plans[ident]=dict(kind='grasp',object=obj,revision=e.revision,stage=None)
            return ident
        def plan_place(obj,support=None,region=None):
            if self.held!=obj or self.occluded:return dict(status='unknown',reason='holding_or_destination_unknown')
            ident=digest(dict(segment=segment['id'],object=obj,support=support,region=region))
            self.plans[ident]=dict(kind='place',object=obj,support=support,region=region,revision=e.revision,stage=None)
            return ident
        def execute_stage(ident,stage):
            e.checkpoint(segment);p=self.plans[ident]
            if p['revision']!=e.revision:raise ValueError('Stale plan')
            allowed={'grasp':{'approach','grasp','lift'},'place':{'approach','place','retreat'}}
            if stage not in allowed[p['kind']]:raise ValueError('Invalid stage')
            wait(8);e.checkpoint(segment);p['stage']=stage;self.pending=p;self.restored=None
            if p['kind']=='place' and stage=='place':self.recorded_descent=p['object']
            return dict(status='verified',fixture_only=True)
        def gripper(command):
            if command not in {'open','closed'}:raise ValueError('Unknown gripper command')
            e.checkpoint(segment);wait(4);p=self.pending
            if command=='closed':
                if not p or p['kind']!='grasp' or p['stage']!='grasp':raise ValueError('No admitted grasp')
                if not self.missed:
                    self.held=p['object'];self.relations.pop(self.held,None);self.regions.pop(self.held,None)
            else:
                if p and p['kind']=='grasp' and self.held is None:return dict(status='verified',fixture_only=True)
                # plan_grasp is a pure proposal; initial empty opening is safe.
                if self.held is None and any(row['kind']=='grasp' for row in self.plans.values()):return dict(status='verified',fixture_only=True)
                if self.refuse_release:return dict(status='unknown',reason='fixture_release_evidence_missing')
                if not p or p['kind']!='place' or p['stage']!='place' or self.occluded:
                    return dict(status='unknown',reason='release_requires_current_destination_evidence')
                if p.get('support'):self.relations[self.held]=p['support']
                if p.get('region'):self.regions[self.held]=p['region']
                self.held=None;self.recorded_descent=None
            return dict(status='verified',fixture_only=True)
        def inspect(obj,evidence="geometry"):
            e.event('evidence_acquisition_started',object=obj,before_evidence_ref=e.snapshot.get('evidence_ref'))
            before=e.used.copy();start=time.monotonic();views=0
            while self.occluded and views<2:
                e.checkpoint(segment);views+=1;self.views+=1
                e.event('view_attempt',object=obj,view_index=views,fixture_only=True)
                wait(5)
                if self.restore_after_view:self.occluded=False
            result=dict(status='unknown' if self.occluded else 'available',views_used=views,
                        object=obj,evidence_ref=e.snapshot.get('evidence_ref'),fixture_only=True,
                        motion_steps=e.used['motion_steps']-before['motion_steps'],wall_seconds=time.monotonic()-start)
            e.event('evidence_acquisition_finished',**result);return result
        def restore(obj):
            e.checkpoint(segment)
            if self.recorded_descent!=obj or self.held!=obj:return dict(status='unknown',reason='fixture_recorded_path_missing')
            wait(8);self.recorded_descent=None;self.restored=obj;self.refuse_release=False;self.occluded=False
            return dict(status='verified',fixture_only=True)
        def _prim_done(name, payload):
            out = dict(primitive=name, evidence_ref=e.snapshot.get('evidence_ref'), fixture_only=True, **payload)
            segment['primitive_result'] = out
            e.event('universal_primitive_finished', **out)
            return out
        def prim_localize_3d(query, camera=None, pixel_uv=None):
            e.checkpoint(segment)
            if self.occluded:
                return _prim_done('localize_3d', dict(status='unknown', query=query, reason='occluded_fixture'))
            return _prim_done('localize_3d', dict(status='verified', query=query, camera=camera or 'overview',
                position_xyz=[0.0, 0.0, 0.85], bbox_min_xyz=[-0.03, -0.03, 0.80], bbox_max_xyz=[0.03, 0.03, 0.90],
                surface_normal_xyz=[0.0, 0.0, 1.0], extent_xyz=[0.06, 0.06, 0.10]))
        def prim_propose_contact(target, mode, max_candidates=4):
            e.checkpoint(segment)
            if self.occluded:
                return _prim_done('propose_contact', dict(status='unknown', target=target, mode=mode, candidates=[]))
            cand = dict(contact_xyz=[0.0, 0.0, 0.85], approach_xyz=[0.0, 0.0, 0.97],
                quat_wxyz=[0.0, 0.0, 1.0, 0.0], normal_xyz=[0.0, 0.0, 1.0], score=0.9, provider='fixture')
            return _prim_done('propose_contact', dict(status='verified', target=target, mode=mode, candidates=[cand]))
        def prim_look_at(target_xyz, camera=None, distance_m=0.35):
            e.checkpoint(segment); wait(5); self.views += 1
            if self.restore_after_view: self.occluded = False
            return _prim_done('look_at', dict(status='verified', camera=camera or 'wrist', views_used=1, tcp_xyz=target_xyz))
        def prim_move_free(arm, target_xyz, target_wxyz, exclude_object=None, held_bounds_xyz=None, speed_scale=0.5):
            e.checkpoint(segment); wait(6)
            return _prim_done('move_free', dict(status='verified', arm=arm, tcp_xyz=target_xyz, tcp_wxyz=target_wxyz, collision_aware=True))
        def prim_move_compliant(arm, delta_xyz, frame, stiffness='medium', stop_on_force_n=None, speed_scale=0.25):
            e.checkpoint(segment); wait(4)
            return _prim_done('move_compliant', dict(status='verified', arm=arm, delta_xyz=delta_xyz, frame=frame, termination='target_reached'))
        def prim_rotate_tool(arm, axis, angle_rad, frame='tool', stop_on_torque_nm=None):
            e.checkpoint(segment); wait(4)
            return _prim_done('rotate_tool', dict(status='verified', arm=arm, axis=axis, rotated_rad=angle_rad, termination='target_reached'))
        def prim_control_ee(arm, command, width_m=None, max_force_n=None, preset=None):
            e.checkpoint(segment); wait(3)
            if command == 'open': self.held = None
            return _prim_done('control_ee', dict(status='verified', arm=arm, command=command, measured_width_m=0.08 if command == 'open' else 0.02))
        def prim_retract_safe(arm, distance_m=0.10, mode='vertical_clearance'):
            e.checkpoint(segment); wait(4)
            return _prim_done('retract_safe', dict(status='verified', arm=arm, mode=mode, distance_m=distance_m, preserved_gripper=True))
        def prim_verify_state(predicates, expectation=None):
            e.checkpoint(segment)
            res = self.verify({'all': predicates}, e.observe())
            return _prim_done('verify_state', dict(status=res['status'], reason=res.get('reason', 'fixture'), checks=res))
        return dict(plan_grasp=plan_grasp,plan_place=plan_place,execute_stage=execute_stage,set_gripper=gripper,
                    inspect_object=inspect,restore_grip_pose=restore,verify_effect=lambda goal:self.verify(goal,e.observe()),
                    localize_3d=prim_localize_3d,propose_contact=prim_propose_contact,look_at=prim_look_at,
                    move_free=prim_move_free,move_compliant=prim_move_compliant,rotate_tool=prim_rotate_tool,
                    control_ee=prim_control_ee,retract_safe=prim_retract_safe,verify_state=prim_verify_state)
