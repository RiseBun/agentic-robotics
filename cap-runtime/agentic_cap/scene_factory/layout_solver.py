import math
import random

DESTINATION = {"on": "plate", "inside": "basket"}
ALLOWED_DEST_ROLES = {"on": "support", "inside": "container"}


def compile_scene(catalog, relation, seed, *, target="akita_black_bowl", destination=None, distractor=False, props=(), mirror=False):
    if type(seed) is not int or seed < 1:
        raise ValueError("seed must be a positive integer")
    if relation not in DESTINATION:
        raise ValueError(f"unsupported relation {relation}")
    source = target
    dest = destination or DESTINATION[relation]
    if source not in catalog or dest not in catalog:
        raise ValueError(f"unknown asset in scene: target={source}, destination={dest}")
    if source == dest:
        raise ValueError("target and destination must be distinct")
    if "role" in catalog[source] and catalog[source]["role"] != "graspable":
        raise ValueError(f"target {source} is not graspable")
    if "role" in catalog[dest] and catalog[dest]["role"] != ALLOWED_DEST_ROLES[relation]:
        raise ValueError(f"destination {dest} role {catalog[dest]['role']} incompatible with relation {relation}")

    extra_props = []
    seen = {source, dest}
    for p in (["red_ramekin"] if distractor else []) + list(props):
        if p not in seen:
            extra_props.append(p)
            seen.add(p)
    names = [source, dest] + extra_props

    rng = random.Random(seed)
    poses, objects = [], []
    for i, name in enumerate(names):
        entry = catalog[name]
        lo, hi = entry["bounds"]
        r = entry["radius"]
        for _ in range(128):
            x = rng.uniform(-0.09, 0.09) if i < 2 else rng.uniform(-0.25, 0.24)
            y = rng.uniform(-0.19, -0.08) if i == 0 else rng.uniform(0.09, 0.20) if i == 1 else rng.uniform(-0.30, 0.30)
            if mirror:
                y = -y
            if extra_props and i >= 2 and abs(x) < 0.12:
                continue
            if all(math.hypot(x - a, y - b) >= r + c + 0.035 for a, b, c in poses):
                break
        else:
            raise ValueError(f"no clear pose for {name} in {relation}/{seed}")
        poses.append((x, y, r))
        objects.append(dict(
            entry,
            id=name,
            world_xy=[x, y],
            yaw_rad=rng.uniform(-math.pi, math.pi),
            spawn_z_offset=0.003 - lo[2],
            diameter_m=2 * r,
            height_m=hi[2] - lo[2],
        ))

    src_label = catalog[source].get("visual_name") or source.replace("_", " ")
    dst_label = catalog[dest].get("visual_name") or dest.replace("_", " ")
    return {
        "schema": "scene_factory.v1",
        "seed": seed,
        "scene_name": f"{source}-{relation}-{dest}-{seed}" + ("-clutter" if distractor else ""),
        "task_language": f"Pick the {src_label} and place it {relation} the {dst_label}",
        "objects": objects,
        "goal": {"relation": relation, "target_id": source, "destination_id": dest},
    }
