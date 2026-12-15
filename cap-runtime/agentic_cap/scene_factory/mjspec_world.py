"""MuJoCo 3.3 MjSpec Dynamic World Editing API (P0-2).

Provides an AI-friendly, zero-kernel-modification world editing layer on top of `mujoco.MjSpec`:
  - create_room(width, depth, wall_height, table_height)
  - add_object(name, shape, size, pos, rgba, mass, friction, free_joint)
  - add_joint(body_name, joint_name, joint_type, axis, range_lim, damping)
  - modify_geometry(geom_name, size, pos, rgba)
  - set_material(geom_name, rgba, friction)
  - place_on_surface(body_name, surface_z, xy)
  - place_inside(body_name, container_center_xyz)
  - inspect_contacts() / simulate(steps)
  - checkpoint() / rollback()
"""
from __future__ import annotations

import copy
from typing import Any

try:
    import mujoco
except ImportError:
    mujoco = None
import numpy as np


class MjSpecWorldEditor:
    """Stateful dynamic MuJoCo 3.3 MjSpec editor with checkpoint/rollback & live contact inspection."""

    def __init__(self, name: str = "eua_world"):
        self.spec = mujoco.MjSpec()
        self.spec.modelname = name
        self.spec.option.timestep = 0.002
        self._model: mujoco.MjModel | None = None
        self._data: mujoco.MjData | None = None
        self._history_xml: list[str] = []

    def checkpoint(self) -> int:
        self.spec.compile()
        self._history_xml.append(self.spec.to_xml())
        return len(self._history_xml) - 1

    def rollback(self, idx: int = -1) -> None:
        xml = self._history_xml[idx]
        self.spec = mujoco.MjSpec.from_string(xml)
        self._model = None
        self._data = None

    def create_room(
        self,
        *,
        floor_size: tuple[float, float] = (3.0, 3.0),
        table_size: tuple[float, float, float] = (0.5, 0.5, 0.025),
        table_height: float = 0.80,
    ) -> dict[str, Any]:
        """Create a base room with floor, lighting, and tabletop."""
        floor = self.spec.worldbody.add_geom()
        floor.name = "room_floor"
        floor.type = mujoco.mjtGeom.mjGEOM_PLANE
        floor.size = [floor_size[0], floor_size[1], 0.1]
        floor.rgba = [0.85, 0.85, 0.85, 1.0]

        light = self.spec.worldbody.add_light()
        light.name = "main_light"
        light.pos = [0.0, 0.0, 2.5]
        light.dir = [0.0, 0.0, -1.0]
        light.diffuse = [0.8, 0.8, 0.8]

        tb = self.spec.worldbody.add_body()
        tb.name = "table"
        tb.pos = [0.0, 0.0, table_height - table_size[2]]
        tg = tb.add_geom()
        tg.name = "table_top"
        tg.type = mujoco.mjtGeom.mjGEOM_BOX
        tg.size = list(table_size)
        tg.rgba = [0.74, 0.56, 0.36, 1.0]
        tg.friction = [0.85, 0.005, 0.0001]
        return {"table_top_z": table_height, "bodies": len(self.spec.bodies)}

    def add_object(
        self,
        name: str,
        *,
        shape: str = "box",
        size: list[float] = (0.04, 0.04, 0.04),
        pos: list[float] = (0.0, 0.0, 0.85),
        rgba: list[float] = (0.2, 0.6, 0.3, 1.0),
        density: float = 1000.0,
        friction: list[float] = (0.8, 0.005, 0.0001),
        free_joint: bool = True,
        parent_body: str | None = None,
    ) -> dict[str, Any]:
        parent = self.spec.worldbody
        if parent_body:
            found = next((b for b in self.spec.bodies if b.name == parent_body), None)
            if found is None:
                raise ValueError(f"Parent body not found: {parent_body}")
            parent = found

        body = parent.add_body()
        body.name = name
        body.pos = list(pos)
        if free_joint:
            j = body.add_joint()
            j.name = f"{name}_free"
            j.type = mujoco.mjtJoint.mjJNT_FREE

        g = body.add_geom()
        g.name = f"{name}_geom"
        shape_map = {
            "box": mujoco.mjtGeom.mjGEOM_BOX,
            "cylinder": mujoco.mjtGeom.mjGEOM_CYLINDER,
            "sphere": mujoco.mjtGeom.mjGEOM_SPHERE,
            "capsule": mujoco.mjtGeom.mjGEOM_CAPSULE,
        }
        if shape not in shape_map:
            raise ValueError(f"Unsupported shape: {shape}")
        g.type = shape_map[shape]
        s_pad = list(size) + [0.0] * (3 - len(size))
        g.size = s_pad[:3]
        g.rgba = list(rgba)
        g.density = float(density)
        g.friction = list(friction)
        return {"body": name, "geom": g.name, "free_joint": free_joint}

    def add_joint(
        self,
        body_name: str,
        joint_name: str,
        *,
        joint_type: str = "slide",
        axis: list[float] = (0.0, -1.0, 0.0),
        range_lim: tuple[float, float] = (0.0, 0.14),
        damping: float = 5.0,
    ) -> dict[str, Any]:
        body = next((b for b in self.spec.bodies if b.name == body_name), None)
        if body is None:
            raise ValueError(f"Body not found: {body_name}")
        j = body.add_joint()
        j.name = joint_name
        j.type = mujoco.mjtJoint.mjJNT_SLIDE if joint_type == "slide" else mujoco.mjtJoint.mjJNT_HINGE
        j.axis = list(axis)
        j.limited = True
        j.range = [float(range_lim[0]), float(range_lim[1])]
        j.damping = float(damping)
        return {"body": body_name, "joint": joint_name, "type": joint_type, "range": list(range_lim)}

    def modify_geometry(
        self,
        geom_name: str,
        *,
        size: list[float] | None = None,
        pos: list[float] | None = None,
        rgba: list[float] | None = None,
    ) -> None:
        g = next((x for x in self.spec.geoms if x.name == geom_name), None)
        if g is None:
            raise ValueError(f"Geom not found: {geom_name}")
        if size is not None:
            g.size = (list(size) + [0.0, 0.0, 0.0])[:3]
        if pos is not None:
            g.pos = list(pos)
        if rgba is not None:
            g.rgba = list(rgba)

    def set_material(self, geom_name: str, *, rgba: list[float] | None = None, friction: list[float] | None = None) -> None:
        g = next((x for x in self.spec.geoms if x.name == geom_name), None)
        if g is None:
            raise ValueError(f"Geom not found: {geom_name}")
        if rgba is not None:
            g.rgba = list(rgba)
        if friction is not None:
            g.friction = list(friction)

    def place_on_surface(self, body_name: str, surface_z: float, xy: tuple[float, float], half_height: float) -> None:
        body = next((b for b in self.spec.bodies if b.name == body_name), None)
        if body is None:
            raise ValueError(f"Body not found: {body_name}")
        body.pos = [float(xy[0]), float(xy[1]), float(surface_z) + float(half_height) + 0.002]

    def place_inside(self, body_name: str, interior_xyz: tuple[float, float, float]) -> None:
        body = next((b for b in self.spec.bodies if b.name == body_name), None)
        if body is None:
            raise ValueError(f"Body not found: {body_name}")
        body.pos = [float(interior_xyz[0]), float(interior_xyz[1]), float(interior_xyz[2])]

    def compile(self) -> tuple[mujoco.MjModel, mujoco.MjData]:
        self._model = self.spec.compile()
        self._data = mujoco.MjData(self._model)
        mujoco.mj_forward(self._model, self._data)
        return self._model, self._data

    def simulate(self, steps: int = 200) -> dict[str, Any]:
        if self._model is None or self._data is None:
            self.compile()
        for _ in range(int(steps)):
            mujoco.mj_step(self._model, self._data)
        return {
            "steps": int(steps),
            "sim_time": round(float(self._data.time), 4),
            "ncon": int(self._data.ncon),
            "nbody": int(self._model.nbody),
            "njnt": int(self._model.njnt),
        }

    def inspect_contacts(self) -> list[dict[str, Any]]:
        if self._model is None or self._data is None:
            self.compile()
        out = []
        for i in range(self._data.ncon):
            c = self._data.contact[i]
            g1 = mujoco.mj_id2name(self._model, mujoco.mjtObj.mjOBJ_GEOM, c.geom1) or str(c.geom1)
            g2 = mujoco.mj_id2name(self._model, mujoco.mjtObj.mjOBJ_GEOM, c.geom2) or str(c.geom2)
            out.append({"geom1": g1, "geom2": g2, "dist_m": round(float(c.dist), 5)})
        return out
