"""NVIDIA Kitchen MJCF (Lightwheel), CC BY 4.0. See docs/scene-factory.md."""
import xml.etree.ElementTree as ET
import numpy as np


def prepare(path, out):
    """Resolve class defaults before robosuite extracts the object subtree."""
    import mujoco
    root = ET.parse(path)
    defaults = {d.get("class"): d.find("geom").attrib for d in root.findall(".//default[@class]") if d.find("geom") is not None}
    for asset in root.findall("asset/*[@file]"):
        asset.set("file", str((path.parent / asset.get("file")).resolve()))
    for body in root.iter("body"):
        for geom in body.findall("geom"):
            cls = geom.attrib.pop("class", "")
            if cls in ("region", "spawn"):
                body.remove(geom)
                continue
            if cls not in ("collision", "visual") or geom.get("type") != "mesh":
                raise ValueError(f"unreviewed geometry in {path}")
            geom.attrib = {**defaults.get(cls, {}), **geom.attrib}
            if cls == "collision":
                geom.set("density", "200")  # approximate bulk density for background props
                geom.set("group", "0")
            else:
                geom.attrib.update(group="1", contype="0", conaffinity="0", mass="0")
        for site in body.findall("site"):
            body.remove(site)
    for node in root.findall("default"):
        root.getroot().remove(node)
    root.write(out)
    model = mujoco.MjModel.from_xml_path(str(out))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    points = []
    for i in np.flatnonzero(model.geom_contype):
        mesh = model.geom_dataid[i]
        start = model.mesh_vertadr[mesh]
        xyz = model.mesh_vert[start:start+model.mesh_vertnum[mesh]]
        points.extend(xyz @ data.geom_xmat[i].reshape(3, 3).T + data.geom_xpos[i])
    pts = np.asarray(points)
    return dict(xml_path=str(out.resolve()), role="distractor",
                bounds=[pts.min(0).tolist(), pts.max(0).tolist()],
                radius=float(np.linalg.norm(pts[:, :2], axis=1).max()))
