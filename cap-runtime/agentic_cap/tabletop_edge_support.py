"""Current top/table edges condition a conservative upright-box support region.

No simulator data, historical masks or learned success declarations are inputs.
The measured size prior is reused; current edge witnesses locate the region.
"""
import copy,hashlib,json
import numpy as np

UNCERTAINTY=.01
MIN_PIXELS=24
MIN_LINE_SPAN=.025
MAX_LINE_RESIDUAL=.0015


def reference_signature(reference):
    value=[np.asarray(reference['surface_span_xyz']).tolist(),reference.get('observed_height_m'),reference.get('captured_at'),reference.get('surface_q02_xyz'),reference.get('surface_q98_xyz')]
    return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()


def estimate_region(camera,mask,measured,reference,alias):
    def no(reason):return dict(status='unknown',reason=reason)
    try:
        width=np.asarray(reference['surface_span_xyz'],float);lo=np.asarray(measured['surface_q02_xyz'],float);hi=np.asarray(measured['surface_q98_xyz'],float)
        missing=np.flatnonzero(hi[:2]-lo[:2]<.65*width[:2])
        if len(missing)!=1:return no('edge_completion_requires_one_missing_axis')
        normal=np.asarray(measured.get('plane_normal_xyz',[0,0,0]));height=reference.get('observed_height_m')
        topz=float(measured['surface_median_xyz'][2])
        if width.shape!=(3,) or not np.isfinite(width).all() or np.any(width[:2]<=0) or not height or not np.isfinite(height) or not np.isfinite(topz):return no('invalid_size_or_height_prior')
        if abs(normal[2])<.95 or measured.get('plane_residual_m',1)>.003:return no('current_top_not_planar')
        if not height or reference.get('height_reference')=='observed_support_surface' or abs(topz-(.8+height))>.006:
            return no('top_height_not_tied_to_calibrated_table_reference')
        depth=np.asarray(camera['depth']);mask=np.asarray(mask,bool);K=np.asarray(camera['intrinsics']);T=np.asarray(camera['camera_to_world'])
        if (mask.shape!=depth.shape or K.shape!=(3,3) or T.shape!=(4,4) or not np.isfinite(K).all() or not np.isfinite(T).all()
            or min(K[0,0],K[1,1])<=0 or not np.allclose(T[3],[0,0,0,1])
            or not np.allclose(T[:3,:3].T@T[:3,:3],np.eye(3),atol=1e-4) or abs(np.linalg.det(T[:3,:3])-1)>1e-4):return no('invalid_edge_camera')
        valid=np.isfinite(depth)&(depth>.05)&(depth<3);safe=np.where(valid,depth,0.);yy,xx=np.indices(depth.shape)
        local=np.stack([(xx-K[0,2])*safe/K[0,0],(yy-K[1,2])*safe/K[1,1],safe],axis=-1)
        world=local@T[:3,:3].T+T[:3,3]
        top=mask&valid&(abs(world[:,:,2]-topz)<.003)
        table=valid&(abs(world[:,:,2]-.8)<.006)&(topz-world[:,:,2]>.012)
        y,x=np.nonzero(top);points=[];outside=[];pixels=[];h,w=depth.shape
        for dy,dx in [(0,1),(0,-1),(1,0),(-1,0)]:
            ny,nx=y+dy,x+dx;inside=(ny>=0)&(ny<h)&(nx>=0)&(nx<w)
            sy,sx,ny,nx=y[inside],x[inside],ny[inside],nx[inside]
            use=table[ny,nx]&~top[ny,nx]
            points.append(world[sy[use],sx[use]]);outside.append(world[ny[use],nx[use]]);pixels.append(sy[use]*w+sx[use])
        points=np.concatenate(points);outside=np.concatenate(outside);pixels=np.concatenate(pixels)
        if len(points)<MIN_PIXELS:return no('no_valid_top_to_table_edge')
        edges=[]
        for axis in [0,1]:
            bins=np.round(points[:,axis]/.002).astype(int)
            for key in sorted(set(bins),key=lambda v:np.count_nonzero(bins==v),reverse=True)[:8]:
                use=abs(points[:,axis]-key*.002)<.002
                ids=np.flatnonzero(use);_,unique=np.unique(pixels[ids],return_index=True);ids=ids[unique]
                if len(ids)<MIN_PIXELS:continue
                sample=points[ids];other=outside[ids];bound=float(np.median(sample[:,axis]))
                inliers=abs(sample[:,axis]-bound)<=MAX_LINE_RESIDUAL
                if np.mean(inliers)<.9 or np.count_nonzero(inliers)<MIN_PIXELS:continue
                sample=sample[inliers];other=other[inliers];ids=ids[inliers]
                bound=float(np.median(sample[:,axis]));residual=float(np.max(abs(sample[:,axis]-bound)))
                span=float(np.ptp(sample[:,1-axis]));delta=other[:,axis]-sample[:,axis];direction=1 if np.median(delta)>0 else -1
                if span<MIN_LINE_SPAN or residual>MAX_LINE_RESIDUAL or abs(float(np.median(delta)))<.003 or np.mean(delta*direction>.001)<.95:continue
                if any(e['axis']==axis and e['outward']==direction and abs(e['coordinate']-bound)<.003 for e in edges):continue
                edges.append(dict(axis=axis,coordinate=bound,outward=direction,pixels=len(ids),line_span_m=span,residual_m=residual))
        rawlo,rawhi=lo.copy(),hi.copy();inferred=[]
        for axis in [0,1]:
            candidates=[]
            for edge in edges:
                if edge['axis']!=axis:continue
                a,b=(edge['coordinate'],edge['coordinate']+width[axis]) if edge['outward']<0 else (edge['coordinate']-width[axis],edge['coordinate'])
                candidates.append([a,b])
            if not candidates:
                if axis in missing:return no('missing_axis_has_no_observed_natural_edge')
                continue
            candidates=np.asarray(candidates)
            if np.any(np.ptp(candidates,axis=0)>UNCERTAINTY) or lo[axis]<np.max(candidates[:,0])-UNCERTAINTY or hi[axis]>np.min(candidates[:,1])+UNCERTAINTY:
                if axis in missing:return no('edge_hypotheses_or_measured_surface_conflict')
                continue
            rawlo[axis]=np.max(candidates[:,0]);rawhi[axis]=np.min(candidates[:,1]);inferred.append(axis)
        if int(missing[0]) not in inferred:return no('critical_edge_not_established')
        usablelo,usablehi=rawlo.copy(),rawhi.copy()
        for axis in inferred:usablelo[axis]+=UNCERTAINTY;usablehi[axis]-=UNCERTAINTY
        if np.any(usablehi[:2]-usablelo[:2]<.015):return no('usable_support_region_too_small')
        floor=world[table]
        conflicts=np.all(floor[:,:2]>usablelo[:2],axis=1)&np.all(floor[:,:2]<usablehi[:2],axis=1)
        if np.any(conflicts):return no('current_table_inside_inferred_solid_support')
        return dict(status='available',schema=1,method='current_top_table_edges_and_measured_size_inset',
            lower_xyz=usablelo.tolist(),upper_xyz=usablehi.tolist(),axes=inferred,edges=edges,
            observed_lower_xyz=lo.tolist(),observed_upper_xyz=hi.tolist(),
            uncertainty_m=UNCERTAINTY,table_samples_checked=len(floor),interior_table_conflicts=0,
            camera=alias,captured_at=float(camera['captured_at']),control_step=camera.get('control_step'),
            evidence_ref=camera.get('evidence_ref'),reference_signature=reference_signature(reference),
            scope='conservative_region_for_known_upright_solid_box_on_calibrated_table')
    except (KeyError,ValueError,TypeError,IndexError):return no('edge_input_incomplete')


def validated_region(current,reference):
    candidates=[]
    for candidate in current.get('edge_support_regions',[]):
        try:
            if candidate.get('status')!='available' or candidate.get('schema')!=1 or candidate['reference_signature']!=reference_signature(reference):continue
            if abs(candidate['captured_at']-current['captured_at'])>.05 or candidate['camera'] not in current.get('contributing_cameras',[current.get('camera')]):continue
            view=current.get('view_geometry',{}).get(candidate['camera'],{})
            if not np.allclose(candidate['observed_lower_xyz'],view['surface_q02_xyz'],atol=1e-8,rtol=0) or not np.allclose(candidate['observed_upper_xyz'],view['surface_q98_xyz'],atol=1e-8,rtol=0):continue
            source=current.get('evidence_source')
            if not source or candidate['control_step']!=source['control_step']:continue
            observation=next((o for o in source['observations'] if o['camera']==candidate['camera']),None)
            if not observation or observation['evidence_ref']!=candidate['evidence_ref'] or abs(observation['captured_at']-candidate['captured_at'])>1e-6:continue
            lower=np.asarray(candidate['lower_xyz'],float);upper=np.asarray(candidate['upper_xyz'],float)
            if not np.isfinite(np.r_[lower,upper]).all() or np.any(upper[:2]<=lower[:2]):continue
            candidates.append(candidate)
        except (KeyError,ValueError,TypeError):continue
    if not candidates:return None
    # Multiple coherent views may only tighten a region; never union hidden area.
    lower=np.max([c['lower_xyz'] for c in candidates],axis=0);upper=np.min([c['upper_xyz'] for c in candidates],axis=0)
    if np.any(upper[:2]-lower[:2]<.015):return None
    result=copy.deepcopy(current);result.update(surface_q02_xyz=lower.tolist(),surface_q98_xyz=upper.tolist(),
        completion=dict(method='current_top_table_edges_and_measured_size_inset',axes=sorted(set(a for c in candidates for a in c['axes'])),
            uncertainty_m=UNCERTAINTY,reference_captured_at=reference.get('captured_at'),reference_evidence_source=reference.get('evidence_source'),
            witnesses=[{k:c[k] for k in ['camera','captured_at','control_step','evidence_ref','edges','table_samples_checked','interior_table_conflicts']} for c in candidates]))
    return result
