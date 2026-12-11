"""Deterministic 3D Spatial Relation Graph computed strictly from public RGB-D localized bounding boxes.

Zero simulator ground truth is accessed. Transforms raw 3D bounding boxes from
open-vocabulary perception (e.g. SAM3 + calibrated metric depth) into concise,
verifiable spatial facts (on_top_of, inside_or_shelf_of, next_to, between, nearest)
to offload 3D mental arithmetic from the S2 VLM and prevent mis-grounding identical instances.
"""
import math
import numpy as np


def _base_class(key):
    return str(key).split('#', 1)[0].strip().lower()


def _canonical_objects(objects_dict):
    """Deduplicate alias keys (e.g. 'black bowl' vs 'black bowl#0') keeping '#i' IDs."""
    canonical = {}
    has_indexed = {_base_class(k) for k in objects_dict if '#' in k}
    for k, v in objects_dict.items():
        if '#' not in k and _base_class(k) in has_indexed:
            continue
        if not isinstance(v, dict) or 'bbox_min_xyz' not in v or 'bbox_max_xyz' not in v:
            continue
        canonical[k] = v
    return canonical


def _bbox_iou_3d(lo_a, hi_a, lo_b, hi_b):
    inter_lo = np.maximum(lo_a, lo_b)
    inter_hi = np.minimum(hi_a, hi_b)
    inter_dims = np.maximum(0.0, inter_hi - inter_lo)
    inter_vol = float(np.prod(inter_dims))
    if inter_vol <= 0.0:
        return 0.0
    vol_a = float(np.prod(np.maximum(1e-4, hi_a - lo_a)))
    vol_b = float(np.prod(np.maximum(1e-4, hi_b - lo_b)))
    return inter_vol / max(1e-9, vol_a + vol_b - inter_vol)


def compute_spatial_relations(objects_dict):
    """Compute a structured 3D Spatial Relation Graph from public localized object geometry."""
    objs = _canonical_objects(objects_dict)
    keys = sorted(objs.keys())
    if len(keys) < 1:
        return dict(per_object={}, relations=[], between_relations=[])

    geom = {}
    for k in keys:
        lo = np.asarray(objs[k]['bbox_min_xyz'], dtype=np.float64)
        hi = np.asarray(objs[k]['bbox_max_xyz'], dtype=np.float64)
        center = (lo + hi) / 2.0
        radius = float(max(hi[0] - lo[0], hi[1] - lo[1]) / 2.0)
        geom[k] = dict(lo=lo, hi=hi, center=center, radius=radius, cls=_base_class(k))

    per_object = {}
    pairwise = []
    overlapping_pairs = set()
    for a in keys:
        ga = geom[a]
        neighbors = []
        for b in keys:
            if a == b or ga['cls'] == geom[b]['cls']:
                continue
            gb = geom[b]
            xy_dist = float(np.linalg.norm(ga['center'][:2] - gb['center'][:2]))
            dist_3d = float(np.linalg.norm(ga['center'] - gb['center']))
            dz = float(ga['center'][2] - gb['center'][2])
            iou_3d = _bbox_iou_3d(ga['lo'], ga['hi'], gb['lo'], gb['hi'])
            in_b_xy = bool(
                (gb['lo'][0] - 0.025 <= ga['center'][0] <= gb['hi'][0] + 0.025)
                and (gb['lo'][1] - 0.025 <= ga['center'][1] <= gb['hi'][1] + 0.025)
            )
            rel = 'near'
            # Detect duplicate cross-query detections of the exact same physical object FIRST!
            if dist_3d < 0.028 or iou_3d > 0.35:
                rel = 'same_or_overlapping_with'
                overlapping_pairs.add((a, b))
                overlapping_pairs.add((b, a))
            # Check vertical stacking / containment using 3D bounding-box footprint (not loose circle)
            elif (in_b_xy or xy_dist <= max(0.06, gb['radius'] + 0.015)) and ga['lo'][2] >= gb['hi'][2] - 0.030 and dz > 0.015:
                rel = 'on_top_of'
            elif (
                in_b_xy
                and gb['lo'][2] - 0.015 <= ga['center'][2] <= gb['hi'][2] + 0.010
                and ga['lo'][2] < gb['hi'][2] - 0.015
                and (gb['hi'][2] - gb['lo'][2]) > 0.08
            ):
                rel = 'inside_compartment_of'
            elif xy_dist <= 0.18 and abs(float(ga['lo'][2] - gb['lo'][2])) <= 0.045:
                rel = 'next_to'
            neighbors.append(dict(
                other=b,
                relation=rel,
                xy_distance_m=round(xy_dist, 3),
                dz_m=round(dz, 3),
            ))
            if rel == 'same_or_overlapping_with':
                if a < b:
                    pairwise.append(f'{a} same_or_overlapping_with {b} (dist={dist_3d:.2f}m; duplicate detection of same object)')
            elif rel in {'on_top_of', 'inside_compartment_of', 'next_to'}:
                pairwise.append(f'{a} {rel} {b} (xy={xy_dist:.2f}m, dz={dz:+.2f}m)')
        neighbors.sort(key=lambda item: item['xy_distance_m'])
        per_object[a] = dict(
            center_xyz=[round(float(x), 3) for x in ga['center']],
            z_range=[round(float(ga['lo'][2]), 3), round(float(ga['hi'][2]), 3)],
            nearest=neighbors[:3],
        )

    # Ternary 'between' relation for disambiguating objects lying between two landmarks
    between = []
    for a in keys:
        ga = geom[a]
        landmarks = [k for k in keys if k != a and geom[k]['cls'] != ga['cls'] and (a, k) not in overlapping_pairs]
        for i in range(len(landmarks)):
            for j in range(i + 1, len(landmarks)):
                x, y = landmarks[i], landmarks[j]
                if geom[x]['cls'] == geom[y]['cls'] or (x, y) in overlapping_pairs:
                    continue
                px, py, pa = geom[x]['center'][:2], geom[y]['center'][:2], ga['center'][:2]
                seg = py - px
                seg_len = float(np.linalg.norm(seg))
                if not 0.10 <= seg_len <= 0.50:
                    continue
                t = float(np.dot(pa - px, seg) / (seg_len * seg_len))
                if not 0.18 <= t <= 0.82:
                    continue
                proj = px + t * seg
                perp = float(np.linalg.norm(pa - proj))
                if perp <= 0.065:
                    between.append(f'{a} between ({x}, {y}) (offset={perp:.2f}m)')

    return dict(
        per_object=per_object,
        relations=pairwise[:16],
        between_relations=between[:8],
    )
