import numpy as np

from .asset_catalog import SIGNS


def _contacts(sim):
    bodies = sim.model.geom_bodyid
    for i in range(sim.data.ncon):
        c = sim.data.contact[i]
        yield c.geom1, c.geom2, int(bodies[c.geom1]), int(bodies[c.geom2]), c.dist


def settle(env):
    sim = env.sim
    ids = list(env._v2s_body_ids.values())
    table = sim.model.geom_name2id("table_collision")
    stable = 0
    for _ in range(350):
        before = np.asarray(sim.data.body_xpos[ids]).copy()
        sim.step()
        after = np.asarray(sim.data.body_xpos[ids])
        supported = set()
        bad = False
        for a, b, ba, bb, distance in _contacts(sim):
            if ba not in ids and bb not in ids:
                continue
            if a == table:
                supported.add(bb)
            elif b == table:
                supported.add(ba)
            else:
                bad = True
            bad |= distance < -0.003
        upright = np.all(sim.data.body_xmat[ids, 8] > 0.98)
        still = np.max(np.linalg.norm(after-before, axis=1)) < 0.00005
        stable = stable + 1 if upright and still and not bad and set(ids) <= supported else 0
        if stable >= 25:
            return
    raise ValueError("scene failed MuJoCo settling checks")


def check_success(env, diagnostics=None):
    """Private scoring requires physical support from the exact destination."""
    sim = env.sim
    goal = env.spec["goal"]
    t, d = (env._v2s_body_ids[goal[k]] for k in ("target_id", "destination_id"))
    supports = {b if a == t else a for _, _, a, b, dist in _contacts(sim)
                if (a == t) != (b == t) and dist <= 0.001}
    if diagnostics is not None:
        diagnostics.update(destination_only=supports == {d}, upright=float(sim.data.body_xmat[t, 8]))
    if supports != {d} or sim.data.body_xmat[t, 8] < 0.94:
        return False
    target, dest = sim.data.body_xpos[[t, d]]
    if goal["destination_id"] == "wooden_tray":
        local = (target-dest) @ sim.data.body_xmat[d].reshape(3,3)
        return bool(abs(local[0]) < 0.11 and abs(local[1]) < 0.055 and local[2] > 0)
    if goal["relation"] == "on":
        return bool(np.linalg.norm(target[:2] - dest[:2]) < 0.03 and target[2] > dest[2])
    meta = env._v2s_obj_meta[goal["destination_id"]]
    sid = sim.model.site_name2id(f'{meta["id"]}_{meta["containment_site"]}')
    center = sim.data.site_xpos[sid]
    frame = sim.data.site_xmat[sid].reshape(3, 3)
    geoms = np.flatnonzero((sim.model.geom_bodyid == t) & (sim.model.geom_group == 0))
    excess = []
    for g in geoms:
        mesh = sim.model.geom_dataid[g]
        if mesh >= 0 and sim.model.geom_type[g] == 7:
            start = sim.model.mesh_vertadr[mesh]
            corners = sim.model.mesh_vert[start:start+sim.model.mesh_vertnum[mesh]]
        else:
            corners = SIGNS * sim.model.geom_size[g]
        world = corners @ sim.data.geom_xmat[g].reshape(3, 3).T + sim.data.geom_xpos[g]
        excess.append(np.abs((world-center) @ frame).max(axis=0) - sim.model.site_size[sid])
    if not excess:
        return False
    maximum = np.max(excess, axis=0)
    if diagnostics is not None:
        diagnostics["outside_site_m"] = maximum.tolist()
    return bool(np.all(maximum <= 0.003))


def inspect_layout(env):
    """Private preflight. Test visible geom pixels and position-only Panda IK."""
    import mujoco
    from scipy.optimize import least_squares

    sim = env.sim
    model = sim.model._model
    data = mujoco.MjData(model)
    data.qpos[:] = sim.data.qpos
    arm = env.robots[0]
    idx = np.asarray(arm._ref_joint_pos_indexes)
    joints = model.dof_jntid[np.asarray(arm._ref_joint_vel_indexes)]
    bounds = model.jnt_range[joints].T
    site = arm.eef_site_id
    seg = sim.render(width=320, height=240, camera_name="agentview", segmentation=True)
    stats = {}
    for role in ("target_id", "destination_id"):
        name = env.spec["goal"][role]
        body = env._v2s_body_ids[name]
        geom_ids = np.flatnonzero(model.geom_bodyid == body)
        visible = int(np.sum((seg[:, :, 0] == int(mujoco.mjtObj.mjOBJ_GEOM)) &
                             np.isin(seg[:, :, 1], geom_ids)))
        if visible < 60:
            raise ValueError(f"{name} insufficient visible pixels: {visible}")
        point = sim.data.body_xpos[body].copy()
        point[2] += (sum(v[2] for v in env._v2s_obj_meta[name]["bounds"])/2 if role == "target_id" else env._v2s_obj_meta[name]["bounds"][1][2]+0.065)

        def error(q):
            data.qpos[idx] = q
            mujoco.mj_fwdPosition(model, data)
            return data.site_xpos[site] - point

        result = least_squares(error, sim.data.qpos[idx], bounds=bounds, max_nfev=80)
        residual = float(np.linalg.norm(result.fun))
        if not np.isfinite(residual) or residual > 0.005:
            raise ValueError(f"{name} IK residual {residual}")
        stats[name] = dict(visible_pixels=visible, ik_error_m=residual)
    return stats
