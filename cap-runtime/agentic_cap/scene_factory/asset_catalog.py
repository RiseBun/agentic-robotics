from pathlib import Path
from xml.etree import ElementTree

import numpy as np
from scipy.spatial.transform import Rotation

# Core verified native LIBERO MuJoCo assets: (subdir, role, visual_name)
ASSET_SPECS = {
    "akita_black_bowl": ("stable_scanned_objects", "graspable", "black bowl"),
    "white_bowl": ("stable_scanned_objects", "graspable", "white bowl"),
    "red_bowl": ("stable_scanned_objects", "graspable", "red bowl"),
    "plate": ("stable_scanned_objects", "support", "plate"),
    "yellow_plate": ("stable_scanned_objects", "support", "yellow plate"),
    "basket": ("stable_scanned_objects", "container", "basket"),
    "red_ramekin": ("stable_scanned_objects", "distractor", "red ramekin"),
    "alphabet_soup": ("stable_hope_objects", "graspable", "alphabet soup can"),
    "tomato_sauce": ("stable_hope_objects", "graspable", "tomato sauce can"),
    "cream_cheese": ("stable_hope_objects", "graspable", "cream cheese box"),
    "butter": ("stable_hope_objects", "graspable", "butter box"),
    "ketchup": ("stable_hope_objects", "graspable", "ketchup bottle"),
    "chocolate_pudding": ("stable_hope_objects", "graspable", "chocolate pudding box"),
    "orange_juice": ("stable_hope_objects", "graspable", "orange juice carton"),
    "milk": ("stable_hope_objects", "graspable", "milk carton"),
    "porcelain_mug": ("turbosquid_objects", "graspable", "white mug"),
    "white_yellow_mug": ("turbosquid_objects", "graspable", "yellow and white mug"),
    "red_coffee_mug": ("turbosquid_objects", "graspable", "red mug"),
    "moka_pot": ("turbosquid_objects", "graspable", "moka pot"),
}
ROLES = {k: v[1] for k, v in ASSET_SPECS.items()}
SIGNS = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])

_QUAT_X90_WXYZ = [0.7071067811865476, 0.7071067811865476, 0.0, 0.0]
CANONICAL_QUAT_WXYZ = {
    "alphabet_soup": _QUAT_X90_WXYZ,
    "tomato_sauce": _QUAT_X90_WXYZ,
    "ketchup": _QUAT_X90_WXYZ,
    "orange_juice": _QUAT_X90_WXYZ,
    "milk": _QUAT_X90_WXYZ,
}

AUTO_DISCOVER_SUBDIRS = [
    ("stable_hope_objects", "graspable"),
    ("stable_scanned_objects", "graspable"),
    ("turbosquid_objects", "graspable"),
    ("articulated_objects", "fixture"),
]


def _geom_local_corners(geom) -> np.ndarray | None:
    gtype = geom.get("type", "sphere")
    size_str = geom.get("size")
    if not size_str:
        return None
    size = np.fromstring(size_str, sep=" ")
    if gtype == "box" and len(size) >= 3:
        ext = size[:3]
    elif gtype == "cylinder" and len(size) >= 2:
        ext = np.array([size[0], size[0], size[1]])
    elif gtype == "capsule" and len(size) >= 2:
        ext = np.array([size[0], size[0], size[1] + size[0]])
    elif gtype == "sphere" and len(size) >= 1:
        ext = np.array([size[0], size[0], size[0]])
    else:
        return None
    q = np.fromstring(geom.get("quat", "1 0 0 0"), sep=" ")
    p = np.fromstring(geom.get("pos", "0 0 0"), sep=" ")
    return Rotation.from_quat(q[[1, 2, 3, 0]]).apply(SIGNS * ext) + p


def _parse_asset_xml(xml: Path, name: str, role: str, visual_name: str, category: str) -> dict | None:
    try:
        root = ElementTree.parse(xml).getroot()
    except Exception:
        return None
    body = root.find("./worldbody/body/body[@name='object']")
    if body is None:
        body = root.find("./worldbody/body")
    if body is None:
        return None

    vertices = []
    for geom in body.iter("geom"):
        if geom.get("group", "0") != "0":
            continue
        pts = _geom_local_corners(geom)
        if pts is not None:
            vertices.extend(pts)
    if not vertices:
        return None

    vertices = np.asarray(vertices)
    cquat = CANONICAL_QUAT_WXYZ.get(name, [1.0, 0.0, 0.0, 0.0])
    crot = Rotation.from_quat([cquat[1], cquat[2], cquat[3], cquat[0]])
    vertices_upright = crot.apply(vertices)
    canonical_up_local = crot.inv().apply([0.0, 0.0, 1.0]).tolist()
    lo = vertices_upright.min(axis=0).tolist()
    hi = vertices_upright.max(axis=0).tolist()
    dims = [hi[i] - lo[i] for i in range(3)]
    if any(d <= 1e-4 or d > 2.5 for d in dims):
        return None

    eff_role = role
    if name not in ASSET_SPECS:
        if "plate" in name or "tray" in name or "frypan" in name:
            eff_role = "support"
        elif "basket" in name and body.find(".//site[@name='contain_region']") is not None:
            eff_role = "container"
        elif any(k in name for k in ("rack", "shelf", "cabinet", "stove", "microwave", "fridge", "faucet", "caddy", "drainer", "window")):
            eff_role = "fixture"

    entry = {
        "xml_path": str(xml),
        "role": eff_role,
        "category": category,
        "visual_name": visual_name,
        "canonical_quat": list(cquat),
        "canonical_up_local": [round(float(v), 6) for v in canonical_up_local],
        "bounds": [lo, hi],
        "radius": float(np.linalg.norm(vertices_upright[:, :2], axis=1).max()),
    }
    if eff_role == "container" and body.find(".//site[@name='contain_region']") is not None:
        entry["containment_site"] = "contain_region"
    return entry


def load_catalog(root, *, include_extended: bool = True):
    catalog = {}
    root = Path(root)
    for name, (subdir, role, visual_name) in ASSET_SPECS.items():
        xml = (root / subdir / name / f"{name}.xml").resolve()
        if not xml.exists():
            continue
        entry = _parse_asset_xml(xml, name, role, visual_name, subdir)
        if entry is not None:
            catalog[name] = entry

    if not include_extended:
        return catalog

    for subdir, default_role in AUTO_DISCOVER_SUBDIRS:
        sdir = root / subdir
        if not sdir.exists():
            continue
        for item in sorted(sdir.iterdir()):
            if item.is_dir():
                xml = (item / f"{item.name}.xml").resolve()
                name = item.name
            elif item.suffix == ".xml":
                xml = item.resolve()
                name = item.stem
            else:
                continue
            if name in catalog or not xml.exists():
                continue
            vname = name.replace("_", " ")
            entry = _parse_asset_xml(xml, name, default_role, vname, subdir)
            if entry is not None:
                catalog[name] = entry

    return catalog

