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


def _collect_fixture_body_ids(env):
    """Collect all body IDs belonging to static/articulated 3D fixtures (including child drawer bodies)."""
    sim = env.sim
    model = sim.model._model
    roots = set()
    for fobj in getattr(env, "_v2s_fixtures", []):
        try:
            roots.add(sim.model.body_name2id(fobj.root_body))
        except Exception:
            pass
    if not roots:
        return set()
    all_fix = set(roots)
    # Include all descendant bodies (e.g., sliding drawer_tray inside drawer_cabinet!)
    changed = True
    while changed:
        changed = False
        for bid in range(model.nbody):
            if bid not in all_fix and int(model.body_parentid[bid]) in all_fix:
                all_fix.add(bid)
                changed = True
    return all_fix


def settle(env):
    """Step physics until every spawned manipuland rests upright on a valid 3D support chain
    (table, shelf tier, cabinet top, sliding drawer interior, or another supported object)."""
    sim = env.sim
    table_body = sim.model.body_name2id("table")
    fixture_bodies = _collect_fixture_body_ids(env)
    static_supports = {table_body} | fixture_bodies

    items = [(oid, env._v2s_body_ids[oid], env._v2s_obj_meta[oid]) for oid in env._v2s_body_ids]
    ids = [b for _, b, _ in items]
    id_set = set(ids)
    # Track which objects are explicitly allowed to rest on another object (hierarchical placement)
    expected_parents = {}
    for oid, bid, meta in items:
        pl = meta.get("placement") or {}
        pid = pl.get("parent_id")
        if pid and pid in env._v2s_body_ids:
            expected_parents[bid] = env._v2s_body_ids[pid]

    stable = 0
    for _ in range(320):
        before = sim.data.body_xpos[ids].copy()
        sim.step()
        after = sim.data.body_xpos[ids]

        # Build contact graph and propagate support transitively from static_supports!
        adj = {b: set() for b in ids}
        supported = set()
        bad = False
        for g1, g2, a, b, distance in _contacts(sim):
            if a in id_set or b in id_set:
                if distance < -0.004 and g1 != g2:
                    bad = True
                if a in id_set and b in static_supports:
                    supported.add(a)
                elif b in id_set and a in static_supports:
                    supported.add(b)
                elif a in id_set and b in id_set:
                    # Allow object-on-object contact ONLY if declared in hierarchical placement
                    if expected_parents.get(a) == b or expected_parents.get(b) == a:
                        adj[a].add(b)
                        adj[b].add(a)
                    else:
                        bad = True
        # Propagate hierarchical support (e.g., object -> plate -> shelf -> table)
        frontier = list(supported)
        while frontier:
            cur = frontier.pop()
            for nb in adj.get(cur, ()):
                if nb not in supported:
                    supported.add(nb)
                    frontier.append(nb)

        upright = all(_body_upright_z(sim, b, m) > 0.95 for _, b, m in items)
        still = np.max(np.linalg.norm(after - before, axis=1)) < 0.00008
        stable = stable + 1 if upright and still and not bad and id_set <= supported else 0
        if stable >= 25:
            return {"ok": True, "settled_objects": [n for n, _, _ in items]}
    # Build rich per-object failure diagnostics so EUA 2.0 can perform targeted local repair!
    bid_to_name = {b: n for n, b, _ in items}
    unsupported = [n for n, b, _ in items if b not in supported]
    tilted = {n: round(float(_body_upright_z(sim, b, m)), 3) for n, b, m in items if _body_upright_z(sim, b, m) <= 0.95}
    disp = np.linalg.norm(after - before, axis=1)
    moving = {n: round(float(disp[i]) * 1000.0, 3) for i, (n, _, _) in enumerate(items) if disp[i] >= 0.00008}
    pen_pairs, col_pairs = [], []
    for g1, g2, a, b, distance in _contacts(sim):
        if a in id_set or b in id_set:
            na = bid_to_name.get(a) or sim.model.body_id2name(a) or f"body_{a}"
            nb = bid_to_name.get(b) or sim.model.body_id2name(b) or f"body_{b}"
            if distance < -0.004 and g1 != g2:
                pen_pairs.append(f"{na}<->{nb}({distance*1000:.1f}mm)")
            if a in id_set and b in id_set and expected_parents.get(a) != b and expected_parents.get(b) != a:
                col_pairs.append(f"{na}<->{nb}")
    diag = {
        "unsupported_objects": unsupported,
        "tilted_objects": tilted,
        "moving_objects_mm_per_step": moving,
        "penetrations": pen_pairs[:6],
        "unexpected_object_collisions": col_pairs[:6],
    }
    raise ValueError(f"scene failed MuJoCo 3D hierarchical settling checks: {diag}")


def check_success(env, diagnostics=None):
    """Private scoring requires physical support from the exact destination (supports 3D table, plate, basket, and articulated sliding drawer)."""
    sim = env.sim
    goal = env.spec["goal"]
    t_name, d_name = goal["target_id"], goal["destination_id"]
    rel = goal.get("relation", "on")
    t = env._v2s_body_ids[t_name]
    t_meta = env._v2s_obj_meta[t_name]
    t_up = _body_upright_z(sim, t, t_meta)
    supports = {b if a == t else a for _, _, a, b, dist in _contacts(sim)
                if (a == t) != (b == t) and dist <= 0.002}

    if rel == "inside_drawer":
        tray_bid = sim.model.body_name2id(f"{d_name}_drawer_tray")
        jnt_id = sim.model.joint_name2id(f"{d_name}_drawer_slide")
        qadr = int(sim.model.jnt_qposadr[jnt_id])
        open_m = float(sim.data.qpos[qadr])
        bot_gid = sim.model.geom_name2id(f"{d_name}_drw_bot_col")
        bot_pos = sim.data.geom_xpos[bot_gid]
        t_pos = sim.data.body_xpos[t]
        xy_dist = float(np.linalg.norm(t_pos[:2] - bot_pos[:2]))
        in_tray = (tray_bid in supports) and (xy_dist < 0.095) and (t_pos[2] > bot_pos[2] - 0.01)
        ok = bool(open_m >= 0.05 and in_tray and t_up >= 0.85)
        if diagnostics is not None:
            diagnostics.update(
                drawer_open_m=round(open_m, 4),
                in_drawer_tray=in_tray,
                xy_dist_m=round(xy_dist, 4),
                upright=round(float(t_up), 4),
            )
        return ok

    d = env._v2s_body_ids[d_name]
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
