"""Dynamic MuJoCo / robosuite tabletop environment & LiberoAdapter bridge for Video2Sim scenes (P2).

Loads any `scene_spec.json` produced by `scripts/linux/video2sim_reconstruct.py` into a live
robosuite SingleArmEnv (Franka Panda + JOINT_POSITION controller + agentview & wrist RGB-D cameras)
with parameterized randomization and drop-in compatibility with RUA v3 (`LiberoBackend`) and
our P1 Agentic Data Curation student trainer/evaluator.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class Video2SimTaskMetadata:
    suite_name: str
    task_id: int
    task_name: str
    task_ref: str
    language: str
    family: str
    bddl_path: Path
    init_state_count: int = 0

    def to_manifest_record(self) -> dict[str, Any]:
        return {
            "suite": self.suite_name,
            "task_id": self.task_id,
            "task_name": self.task_name,
            "task_ref": self.task_ref,
            "language": self.language,
            "family": self.family,
            "bddl_path": str(self.bddl_path),
            "init_state_count": self.init_state_count,
        }


class Video2SimRegistry:
    """Minimal registry compatible with `LiberoAdapter`."""

    def __init__(self, scene_spec_path: str | Path):
        self.spec_path = Path(scene_spec_path).resolve()
        self.spec = json.loads(self.spec_path.read_text(encoding="utf-8"))
        scene_name = str(self.spec.get("scene_name") or self.spec_path.parent.name)
        suite = "scene_factory" if self.spec.get("schema") == "scene_factory.v1" else "video2sim"
        self._meta = Video2SimTaskMetadata(
            suite_name=suite,
            task_id=0,
            task_name=scene_name,
            task_ref=f"{suite}:{scene_name}",
            language=str(self.spec.get("task_language") or "Inspect the scene before defining a task"),
            family=suite,
            bddl_path=self.spec_path,
            init_state_count=0,
        )

    def resolve(self, task_ref: Any) -> Video2SimTaskMetadata:
        return self._meta

    def get_init_states(self, metadata: Any) -> list[Any]:
        return []

    def load_init_states(self, metadata: Any) -> list[Any]:
        return []


def _build_env_class(*, preview_only=False):
    from robosuite.environments.manipulation.single_arm_env import SingleArmEnv
    from robosuite.models.arenas import TableArena
    from robosuite.models.objects import MujocoXMLObject
    from robosuite.models.tasks import ManipulationTask
    from robosuite.utils.mjcf_utils import new_element

    class Video2SimTabletopEnv(SingleArmEnv):
        def __init__(
            self,
            scene_spec_path: str | Path,
            controller_configs: dict[str, Any],
            camera_names: list[str] | tuple[str, ...] = ("agentview", "robot0_eye_in_hand"),
            camera_heights: int = 480,
            camera_widths: int = 640,
            camera_depths: bool = True,
            control_freq: float = 20.0,
            horizon: int = 20000,
        ):
            self.spec_path = Path(scene_spec_path).resolve()
            self.spec = json.loads(self.spec_path.read_text(encoding="utf-8"))
            self.table_full_size = tuple(float(x) for x in self.spec.get("table", {}).get("full_size", [1.0, 1.0, 0.05]))
            self.table_offset = tuple(float(x) for x in self.spec.get("table", {}).get("offset", [0.0, 0.0, 0.80]))
            self._v2s_seed = 1
            self._v2s_objects: list[Any] = []
            self._v2s_obj_meta: dict[str, dict[str, Any]] = {}
            self._v2s_body_ids: dict[str, int] = {}

            super().__init__(
                robots="Panda",
                controller_configs=controller_configs,
                gripper_types="default",
                initialization_noise=None,
                use_camera_obs=True,
                has_renderer=False,
                has_offscreen_renderer=True,
                render_camera="agentview",
                control_freq=control_freq,
                horizon=horizon,
                ignore_done=False,
                hard_reset=True,
                camera_names=list(camera_names),
                camera_heights=camera_heights,
                camera_widths=camera_widths,
                camera_depths=camera_depths,
            )

        def seed(self, seed: int):
            self._v2s_seed = int(seed)
            return [self._v2s_seed]

        def _load_model(self):
            super()._load_model()
            xpos = list(self.robots[0].robot_model.base_xpos_offset["table"](self.table_full_size[0]))
            # Keep robot base anchored at standard pedestal height (0.80) while table_offset[2] varies
            self.robots[0].robot_model.set_base_xpos(xpos)

            mujoco_arena = TableArena(
                table_full_size=self.table_full_size,
                table_offset=self.table_offset,
                table_friction=(0.9, 0.005, 0.0001),
            )
            mujoco_arena.set_origin([0, 0, 0])

            # Apply real-photo tabletop texture/color onto the MuJoCo table visual
            table_cfg = self.spec.get("table", {})
            tex_file = table_cfg.get("texture_path")
            if tex_file and Path(tex_file).exists():
                for tex in mujoco_arena.asset.findall("texture"):
                    if tex.get("name") in ("tex-wood", "table_ceramic", "tex-ceramic") or "table" in (tex.get("name") or ""):
                        tex.set("file", str(Path(tex_file).resolve()))
                        tex.set("type", "2d")
                        tex.attrib.pop("builtin", None)
                # Ensure table visual geom uses real-photo wood color fallback if needed
                dom_rgb = table_cfg.get("dominant_rgb")
                if dom_rgb and len(dom_rgb) == 3:
                    r, g, b = dom_rgb[0] / 255.0, dom_rgb[1] / 255.0, dom_rgb[2] / 255.0
                    for mat in mujoco_arena.asset.findall("material"):
                        if "table" in (mat.get("name") or ""):
                            mat.set("rgba", f"{r:.3f} {g:.3f} {b:.3f} 1")
                            mat.set("reflectance", "0.08")

            # Match exact LIBERO agentview camera framing
            mujoco_arena.set_camera(
                camera_name="agentview",
                pos=[0.5886131746834771, 0.0, 1.4903500240372423],
                quat=[
                    0.6380177736282349,
                    0.3048497438430786,
                    0.30484986305236816,
                    0.6380177736282349,
                ],
            )

            if self.spec.get("appearance"):
                from scipy.spatial.transform import Rotation as _Rot
                style = self.spec["appearance"]
                camera = mujoco_arena.worldbody.find(".//camera[@name='agentview']")
                if camera is not None:
                    pos = np.fromstring(camera.get("pos"), sep=" ")
                    cdelta = np.asarray(style.get("camera_delta", [0.0, 0.0, 0.0]), dtype=np.float64)
                    camera.set("pos", " ".join(map(str, pos + cdelta)))
                    ceuler = style.get("camera_euler_deg")
                    if ceuler and any(abs(float(v)) > 1e-6 for v in ceuler):
                        q_wxyz = np.fromstring(camera.get("quat"), sep=" ")
                        r_orig = _Rot.from_quat([q_wxyz[1], q_wxyz[2], q_wxyz[3], q_wxyz[0]])
                        r_jit = _Rot.from_euler("xyz", [float(v) for v in ceuler], degrees=True)
                        q_xyzw = (r_jit * r_orig).as_quat()
                        camera.set("quat", f"{q_xyzw[3]:.6f} {q_xyzw[0]:.6f} {q_xyzw[1]:.6f} {q_xyzw[2]:.6f}")
                brightness = float(style.get("brightness", 1.0))
                tint = np.asarray(style.get("rgb_tint", [1.0, 1.0, 1.0]), dtype=np.float64)
                amb_scale = float(style.get("ambient_scale", 1.0))
                lpos_delta = np.asarray(style.get("light_pos_delta", [0.0, 0.0, 0.0]), dtype=np.float64)
                for light in mujoco_arena.worldbody.iter("light"):
                    rgb = np.fromstring(light.get("diffuse", "0.7 0.7 0.7"), sep=" ")
                    light.set("diffuse", " ".join(map(str, np.clip(rgb * brightness * tint, 0.05, 1.5))))
                    if light.get("ambient") is not None:
                        amb = np.fromstring(light.get("ambient"), sep=" ")
                        light.set("ambient", " ".join(map(str, np.clip(amb * amb_scale, 0.02, 1.0))))
                    if light.get("pos") is not None and np.any(np.abs(lpos_delta) > 1e-6):
                        lp = np.fromstring(light.get("pos"), sep=" ")
                        light.set("pos", " ".join(map(str, lp + lpos_delta)))
                wall = mujoco_arena.asset.find("texture[@name='tex-light-gray-plaster']")
                if wall is not None and style.get("wall"):
                    wall.set("file", style["wall"])

            self._v2s_objects = []
            self._v2s_fixtures = []
            self._v2s_obj_meta = {}
            for item in self.spec.get("objects", []):
                oid = str(item["id"])
                xml_path = str(Path(item["xml_path"]).resolve())
                obj = MujocoXMLObject(
                    fname=xml_path,
                    duplicate_collision_geoms=not item.get("kitchen_mesh", False),
                    name=oid,
                    joints=[dict(type="free", damping="0.0005")],
                )
                self._v2s_objects.append(obj)
                self._v2s_obj_meta[oid] = item

            # Non-flat 3D fixtures (shelves, partition walls, articulated drawer cabinets) welded onto tabletop!
            for fitem in self.spec.get("fixtures", []):
                fid = str(fitem["id"])
                fxml = str(Path(fitem["xml_path"]).resolve())
                fobj = MujocoXMLObject(
                    fname=fxml,
                    duplicate_collision_geoms=False,
                    name=fid,
                    joints=None,
                )
                fx, fy = float(fitem["world_xy"][0]), float(fitem["world_xy"][1])
                fz = float(self.table_offset[2]) + float(fitem.get("spawn_z_offset", 0.001))
                fyaw = float(fitem.get("yaw_rad", 0.0))
                body_el = fobj.get_obj()
                body_el.set("pos", f"{fx:.5f} {fy:.5f} {fz:.5f}")
                body_el.set("quat", f"{math.cos(fyaw / 2.0):.6f} 0 0 {math.sin(fyaw / 2.0):.6f}")
                self._v2s_fixtures.append(fobj)
                self._v2s_obj_meta[fid] = fitem

            self.model = ManipulationTask(
                mujoco_arena=mujoco_arena,
                mujoco_robots=[robot.robot_model for robot in self.robots],
                mujoco_objects=self._v2s_objects + self._v2s_fixtures,
            )

        def _setup_references(self):
            super()._setup_references()
            self._v2s_body_ids = {}
            for obj in self._v2s_objects:
                self._v2s_body_ids[obj.name] = self.sim.model.body_name2id(obj.root_body)

        def _reset_internal(self):
            super()._reset_internal()
            if self.spec.get("schema") == "scene_factory.v1":
                from scipy.spatial.transform import Rotation as _Rot
                from .scene_factory.physics_gate import settle

                # Apply Physics Dynamics DR (friction & mass scaling) cleanly
                pdr = self.spec.get("physics_dr") or {}
                f_scale = float(pdr.get("geom_friction_scale", 1.0))
                m_scale = float(pdr.get("body_mass_scale", 1.0))
                if not hasattr(self, "_v2s_orig_friction"):
                    self._v2s_orig_friction = self.sim.model.geom_friction.copy()
                    self._v2s_orig_mass = self.sim.model.body_mass.copy()
                    self._v2s_orig_inertia = self.sim.model.body_inertia.copy()
                self.sim.model.geom_friction[:] = self._v2s_orig_friction
                self.sim.model.body_mass[:] = self._v2s_orig_mass
                self.sim.model.body_inertia[:] = self._v2s_orig_inertia
                if abs(f_scale - 1.0) > 1e-4:
                    table_bid = self.sim.model.body_name2id("table")
                    target_bids = {table_bid} | set(self._v2s_body_ids.values())
                    for g in range(self.sim.model.ngeom):
                        if self.sim.model.geom_bodyid[g] in target_bids:
                            self.sim.model.geom_friction[g, 0] = np.clip(self._v2s_orig_friction[g, 0] * f_scale, 0.2, 2.0)
                if abs(m_scale - 1.0) > 1e-4:
                    for bid in self._v2s_body_ids.values():
                        self.sim.model.body_mass[bid] = max(0.02, self._v2s_orig_mass[bid] * m_scale)
                        self.sim.model.body_inertia[bid] = np.maximum(1e-6, self._v2s_orig_inertia[bid] * m_scale)

                for obj in self._v2s_objects:
                    meta = self._v2s_obj_meta[obj.name]
                    cquat = meta.get("canonical_quat", [1.0, 0.0, 0.0, 0.0])
                    r_can = _Rot.from_quat([cquat[1], cquat[2], cquat[3], cquat[0]])
                    r_yaw = _Rot.from_euler("z", float(meta["yaw_rad"]), degrees=False)
                    q_xyzw = (r_yaw * r_can).as_quat()
                    q_wxyz = [float(q_xyzw[3]), float(q_xyzw[0]), float(q_xyzw[1]), float(q_xyzw[2])]
                    self.sim.data.set_joint_qpos(obj.joints[0], np.array([
                        *meta["world_xy"], self.table_offset[2] + meta["spawn_z_offset"],
                        *q_wxyz,
                    ]))
                self.sim.forward()
                if not preview_only:
                    settle(self)
                return
            rng = np.random.RandomState(self._v2s_seed)
            rand_cfg = self.spec.get("randomization", {})
            # seed == 1 reproduces the exact reconstructed real-photo layout (digital twin)
            # seed >= 2 applies parameterized domain randomization!
            jitter_xy = 0.0 if self._v2s_seed == 1 else float(rand_cfg.get("pose_jitter_xy", 0.04))
            jitter_yaw = 0.0 if self._v2s_seed == 1 else float(rand_cfg.get("yaw_jitter_rad", 0.6))
            min_clear = float(rand_cfg.get("min_clearance_m", 0.035))
            target_override = rand_cfg.get("target_xy_override")
            goal_target = (self.spec.get("goal") or {}).get("target_id")

            table_top_z = float(self.table_offset[2])
            placed: list[tuple[float, float, float]] = []

            for obj in self._v2s_objects:
                meta = self._v2s_obj_meta[obj.name]
                base_x, base_y = float(meta["world_xy"][0]), float(meta["world_xy"][1])
                rad = 0.5 * float(meta["diameter_m"])
                ht = float(meta["height_m"])

                chosen_x, chosen_y = base_x, base_y
                if target_override and obj.name == goal_target and self._v2s_seed >= 2:
                    # Failure-driven targeted sampling box: [x_min, x_max, y_min, y_max]
                    bx1, bx2, by1, by2 = [float(v) for v in target_override]
                    for _ in range(40):
                        cx = float(rng.uniform(bx1, bx2))
                        cy = float(rng.uniform(by1, by2))
                        if all(math.hypot(cx - px, cy - py) >= (rad + pr + min_clear) for (px, py, pr) in placed):
                            chosen_x, chosen_y = cx, cy
                            break
                elif jitter_xy > 0.0:
                    for _ in range(40):
                        cx = float(np.clip(base_x + rng.uniform(-jitter_xy, jitter_xy), -0.14, 0.13))
                        cy = float(np.clip(base_y + rng.uniform(-jitter_xy, jitter_xy), -0.22, 0.22))
                        if all(math.hypot(cx - px, cy - py) >= (rad + pr + min_clear) for (px, py, pr) in placed):
                            chosen_x, chosen_y = cx, cy
                            break

                placed.append((chosen_x, chosen_y, rad))
                yaw = float(rng.uniform(-jitter_yaw, jitter_yaw)) if jitter_yaw > 0.0 else 0.0
                qw, qz = math.cos(yaw * 0.5), math.sin(yaw * 0.5)
                z_pos = table_top_z + ht * 0.5 + 0.004
                qpos_val = np.array([chosen_x, chosen_y, z_pos, qw, 0.0, 0.0, qz], dtype=np.float64)
                self.sim.data.set_joint_qpos(obj.joints[0], qpos_val)

            self.sim.forward()

        def reward(self, action=None):
            return 1.0 if self._check_success() else 0.0

        def _check_success(self) -> bool:
            if self.spec.get("schema") == "scene_factory.v1":
                from .scene_factory.physics_gate import check_success

                return check_success(self)
            goal = self.spec.get("goal") or {}
            t_id = goal.get("target_id")
            d_id = goal.get("destination_id")
            if t_id not in self._v2s_body_ids or d_id not in self._v2s_body_ids:
                return False
            t_pos = np.asarray(self.sim.data.body_xpos[self._v2s_body_ids[t_id]], dtype=np.float64)
            d_pos = np.asarray(self.sim.data.body_xpos[self._v2s_body_ids[d_id]], dtype=np.float64)
            t_meta = self._v2s_obj_meta[t_id]
            d_meta = self._v2s_obj_meta[d_id]

            xy_dist = float(math.hypot(t_pos[0] - d_pos[0], t_pos[1] - d_pos[1]))
            dest_r = 0.5 * float(d_meta["diameter_m"])
            t_h = float(t_meta["height_m"])
            d_h = float(d_meta["height_m"])
            table_z = float(self.table_offset[2])

            # Check target rests horizontally inside destination footprint & vertically supported (not held mid-air!)
            xy_ok = xy_dist <= max(0.065, dest_r * 0.92)
            z_ok = (t_pos[2] >= table_z + t_h * 0.35) and (t_pos[2] <= table_z + d_h + t_h * 0.85)
            # Ensure robot gripper has actually released / retreated above the target
            eef_pos = np.asarray(self.sim.data.site_xpos[self.robots[0].eef_site_id], dtype=np.float64)
            released_ok = (float(np.linalg.norm(eef_pos - t_pos)) > 0.085) or (eef_pos[2] > t_pos[2] + t_h * 0.55)
            return bool(xy_ok and z_ok and released_ok)

        def check_success(self) -> bool:
            return self._check_success()

    return Video2SimTabletopEnv


class Video2SimEnvWrapper:
    """Thin OffScreenRenderEnv-compatible wrapper expected by `LiberoAdapter`."""

    def __init__(self, scene_spec_path: str | Path, **kwargs: Any):
        import robosuite as suite

        controller_name = kwargs.get("controller", "JOINT_POSITION")
        controller_configs = suite.load_controller_config(default_controller=controller_name)
        env_cls = _build_env_class(preview_only=kwargs.get("preview_only", False))
        self.env = env_cls(
            scene_spec_path=scene_spec_path,
            controller_configs=controller_configs,
            camera_names=kwargs.get("camera_names", ["agentview", "robot0_eye_in_hand"]),
            camera_heights=int(kwargs.get("camera_heights", 480)),
            camera_widths=int(kwargs.get("camera_widths", 640)),
            camera_depths=bool(kwargs.get("camera_depths", True)),
            control_freq=float(kwargs.get("control_freq", 20.0)),
            horizon=int(kwargs.get("horizon", 20000)),
        )

    @property
    def sim(self):
        return self.env.sim

    @property
    def action_spec(self):
        return self.env.action_spec

    def seed(self, seed: int):
        return self.env.seed(seed)

    def _augment_obs(self, obs: dict[str, Any]) -> dict[str, Any]:
        if isinstance(obs, dict) and "robot0_joint_pos" not in obs:
            obs = dict(obs)
            obs["robot0_joint_pos"] = np.asarray(self.env.robots[0]._joint_positions, dtype=np.float64).copy()
        return obs

    def reset(self):
        return self._augment_obs(self.env.reset())

    def step(self, action):
        obs, reward, done, info = self.env.step(action)
        return self._augment_obs(obs), reward, done, info

    def check_success(self) -> bool:
        return self.env.check_success()

    def close(self):
        return self.env.close()


def make_video2sim_adapter(
    scene_spec_path: str | Path,
    *,
    camera_height: int = 480,
    camera_width: int = 640,
    horizon: int = 20000,
    preview_only: bool = False,
):
    from cap_harness.libero.adapter import LiberoAdapter

    spec_path = Path(scene_spec_path).resolve()
    registry = Video2SimRegistry(spec_path)

    def _factory(**kwargs: Any):
        return Video2SimEnvWrapper(spec_path, preview_only=preview_only, **kwargs)

    return LiberoAdapter(
        registry=registry,
        env_factory=_factory,
        camera_height=camera_height,
        camera_width=camera_width,
        horizon=horizon,
        init_mode="seeded",
    )
