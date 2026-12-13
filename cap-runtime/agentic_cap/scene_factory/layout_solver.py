import math
import random

DESTINATION = {"on": "plate", "inside": "basket"}


def compile_scene(catalog, relation, seed, *, distractor=False, props=(), mirror=False, source="akita_black_bowl", dest=None):
    if type(seed) is not int or seed < 1:
        raise ValueError("seed must be a positive integer")
    if relation not in DESTINATION:
        raise ValueError(f"unsupported relation {relation}")
    from .pool import DEST, label
    dest = dest or DESTINATION[relation]
    if DEST.get(dest) != relation or source in DEST:
        raise ValueError("invalid asset roles")
    names = [source, dest] + (["red_ramekin"] if distractor else []) + list(props)
    if len(set(names)) != len(names):
        raise ValueError("duplicate instances")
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
            # Preserve the Panda reset envelope for tall props beside the palm.
            if i >= 2 and math.hypot(x + 0.20, y) < r + 0.125:
                continue
            if props and i >= 2 and abs(x) < 0.12:
                continue
            if all(math.hypot(x-a, y-b) >= r+c+0.035 for a, b, c in poses):
                break
        else:
            raise ValueError(f"no clear pose for {name} in {relation}/{seed}")
        poses.append((x, y, r))
        objects.append(dict(entry, id=name, world_xy=[x, y], yaw_rad=rng.uniform(-math.pi, math.pi),
                            spawn_z_offset=0.003-lo[2], diameter_m=2*r, height_m=hi[2]-lo[2]))
    return {
        "schema": "scene_factory.v1", "seed": seed,
        "scene_name": f"{relation}-{seed}" + ("-clutter" if distractor else ""),
        "task_language": f"Pick the {label(source)} and place it {relation} the {label(dest)}",
        "objects": objects,
        "goal": {"relation": relation, "target_id": source, "destination_id": dest},
    }
