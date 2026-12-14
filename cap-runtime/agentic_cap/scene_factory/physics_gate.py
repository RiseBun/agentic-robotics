import numpy as np

SIGNS = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])


def _contacts(sim):
    for i in range(sim.data.ncon):
        c = sim.data.contact[i]
        a, b = sim.model.geom_bodyid[c.geom1], sim.model.geom_bodyid[c.geom2]
        yield c.geom1, c.geom2, a, b, c.dist


def _body_upright_z(sim, body_id, meta):
    """Return world-Z component of the object's canonical upright axis."""
    up_local = np.asarray(meta.get("canonical_up_local", [0.0, 0.0, 1.0]), dtype=np.float64)
    rot = sim.data.body_xmat[body_id].reshape(3, 3)
    return float((rot @ up_local)[2])


def settle(env):
    """Step physics until every spawned prop rests upright on the table."""
    sim = env.sim
    table_body = sim.model.body_name2id("table")
    items = [(oid, env._v2s_body_ids[oid], env._v2s_obj_meta[oid]) for oid in env._v2s_body_ids]
    ids = [b for _, b, _ in items]
    stable = 0
    for _ in range(300):
        before = sim.data.body_xpos[ids].copy()
        sim.step()
        after = sim.data.body_xpos[ids]
        supported, bad = set(), False
        for g1, g2, a, b, distance in _contacts(sim):
            if {a, b} & set(ids):
                if table_body in (a, b):
                    supported.add(b if a == table_body else a)
                elif a in ids and b in ids:
                    bad = True
                elif g1 != g2:
                    bad |= distance < -0.003
        upright = all(_body_upright_z(sim, b, m) > 0.96 for _, b, m in items)
        still = np.max(np.linalg.norm(after - before, axis=1)) < 0.00005
        stable = stable + 1 if upright and still and not bad and set(ids) <= supported else 0
        if stable >= 25:
            return
    raise ValueError("scene failed MuJoCo settling checks")


def check_success(env, diagnostics=None):
    """Private scoring requires physical support from the exact destination."""
    sim = env.sim
    goal = env.spec["goal"]
    t_name, d_name = goal["target_id"], goal["destination_id"]
    t, d = env._v2s_body_ids[t_name], env._v2s_body_ids[d_name]
    t_meta = env._v2s_obj_meta[t_name]
    t_up = _body_upright_z(sim, t, t_meta)
    supports = {b if a == t else a for _, _, a, b, dist in _contacts(sim)
                if (a == t) != (b == t) and dist <= 0.001}
    if diagnostics is not None:
        diagnostics.update(destination_only=supports == {d}, upright=t_up)
    if supports != {d} or t_up < 0.90:
        return False
    target, dest = sim.data.body_xpos[[t, d]]
    meta = env._v2s_obj_meta[d_name]
    if goal["relation"] == "on":
        dest_r = float(meta.get("radius", 0.06))
        xy_lim = max(0.045, 0.72 * dest_r)
        return bool(np.linalg.norm(target[:2] - dest[:2]) < xy_lim and target[2] > dest[2])
    sid = sim.model.site_name2id(f'{meta["id"]}_{meta["containment_site"]}')
    center = sim.data.site_xpos[sid]
    frame = sim.data.site_xmat[sid].reshape(3, 3)
    geoms = np.flatnonzero((sim.model.geom_bodyid == t) & (sim.model.geom_group == 0))
    excess = []
    for g in geoms:
        corners = SIGNS * sim.model.geom_size[g]
        world = corners @ sim.data.geom_xmat[g].reshape(3, 3).T + sim.data.geom_xpos[g]
        excess.append(np.abs((world - center) @ frame).max(axis=0) - sim.model.site_size[sid])
    if not excess:
        return False
    maximum = np.max(excess, axis=0)
    if diagnostics is not None:
        diagnostics["outside_site_m"] = maximum.tolist()
    # Allow tall objects (cans/bottles/mugs) to protrude slightly above the basket rim while strictly inside XY walls
    return bool(maximum[0] <= 0.006 and maximum[1] <= 0.006 and maximum[2] <= 0.075)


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
        point[2] += (0.035 if role == "target_id" else env._v2s_obj_meta[name]["bounds"][1][2] + 0.065)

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
