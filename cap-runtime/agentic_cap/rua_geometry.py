"""Public RGB-D geometry and short-lived evidence for experimental RUA trials."""
import numpy as np


def footprint(points):
    """Estimate yaw of an elongated top surface. Decline ambiguous shapes."""
    if len(points) < 48:
        return None
    xy = points[:, :2]
    xy = xy[np.all(np.abs(xy - np.median(xy, axis=0)) < 0.13, axis=1)]
    if len(xy) < 48:
        return None
    vals, vecs = np.linalg.eigh(np.cov(xy.T))
    if vals[0] <= 0 or vals[1] < 1.8 * vals[0]:
        return None
    axis = vecs[:, 1]
    if axis[0] < 0:
        axis = -axis
    angle = np.arctan2(axis[1], axis[0])
    width, length = np.ptp(np.quantile(xy @ vecs, [.02, .98], axis=0), axis=0)
    if not (0.012 < width < 0.074 and width * 1.3 < length < 0.19):
        return None
    return [0.0, float(np.cos(angle/2)), float(np.sin(angle/2)), 0.0]


def depth(lo, hi):
    """All coordinates are in robot base frame, not height above the table."""
    span = hi-lo
    if span < .045:
        return float(lo + span * .55)
    return float(lo + span * .56)


def unresolved_hold(width, prior, fresh, tcp):
    """Thin rims need observable motion with the hand when evidence is weak."""
    if width is None or not np.isfinite(width) or width < .03:
        return "jaw_width_indistinguishable_from_empty"
    if not fresh:
        return "missing_post_lift_detection"
    if not any(np.linalg.norm(np.asarray(i["position_xyz"][:2])-tcp[:2]) < .085
               and i["position_xyz"][2] > prior[2]+.04 for i in fresh):
        return "no_lifted_instance_near_tcp"
    return None


def distinct(candidates, failed):
    """Failures retire a pose only while the measured target is stationary."""
    return [c for c in candidates if not any(
        key == c["candidate_key"] and np.linalg.norm(np.asarray(c["contact_xyz"])-point) < .012
        for key,point in failed)]
