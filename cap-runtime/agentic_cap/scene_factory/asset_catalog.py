from pathlib import Path
from xml.etree import ElementTree

import numpy as np
from scipy.spatial.transform import Rotation

# Verified native LIBERO MuJoCo assets: (subdir, role, visual_name)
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


def load_catalog(root):
    catalog = {}
    root = Path(root)
    for name, (subdir, role, visual_name) in ASSET_SPECS.items():
        xml = (root / subdir / name / f"{name}.xml").resolve()
        if not xml.exists():
            continue
        body = ElementTree.parse(xml).find("./worldbody/body/body[@name='object']")
        if body is None:
            raise ValueError(f"missing object body in {xml}")
        vertices = []
        for geom in body.findall("geom"):
            if geom.get("group", "0") != "0":
                continue
            if geom.get("type") != "box":
                raise ValueError(f"unsupported collision geometry in {xml}")
            q = np.fromstring(geom.get("quat", "1 0 0 0"), sep=" ")
            p = np.fromstring(geom.get("pos", "0 0 0"), sep=" ")
            size = np.fromstring(geom.attrib["size"], sep=" ")
            vertices.extend(Rotation.from_quat(q[[1, 2, 3, 0]]).apply(SIGNS * size) + p)
        if not vertices:
            raise ValueError(f"no collision geometry in {xml}")
        vertices = np.asarray(vertices)
        entry = {
            "xml_path": str(xml),
            "role": role,
            "visual_name": visual_name,
            "bounds": [vertices.min(axis=0).tolist(), vertices.max(axis=0).tolist()],
            "radius": float(np.linalg.norm(vertices[:, :2], axis=1).max()),
        }
        if role == "container":
            if body.find("site[@name='contain_region']") is None:
                raise ValueError(f"missing containment site in {xml}")
            entry["containment_site"] = "contain_region"
        catalog[name] = entry
    return catalog
