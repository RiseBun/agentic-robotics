from pathlib import Path
from xml.etree import ElementTree

import numpy as np
from scipy.spatial.transform import Rotation

ROLES = {"akita_black_bowl": "graspable", "plate": "support",
         "basket": "container", "red_ramekin": "distractor"}
SIGNS = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])


def load_catalog(root, entries=None):
    catalog = {}
    if entries is None:
        entries = {k: (Path(root)/"stable_scanned_objects"/k/f"{k}.xml", role) for k, role in ROLES.items()}
    for name, (path, role) in entries.items():
        xml = path.resolve()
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
        entry = {"xml_path": str(xml), "role": role,
                 "bounds": [vertices.min(axis=0).tolist(), vertices.max(axis=0).tolist()],
                 "radius": float(np.linalg.norm(vertices[:, :2], axis=1).max())}
        if role == "container":
            if body.find("site[@name='contain_region']") is None:
                raise ValueError(f"missing containment site in {xml}")
            entry["containment_site"] = "contain_region"
        catalog[name] = entry
    return catalog
