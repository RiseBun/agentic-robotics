"""End-to-end smoke test for LIBERO-PRO + ASPIRE + SAM3 + GraspNet + cuRobo on Thor."""
import time
import numpy as np
from pathlib import Path

# Ensure ~/.libero/config.yaml exists non-interactively
cfg_dir = Path.home() / ".libero"
cfg_dir.mkdir(exist_ok=True)
libero_root = Path("/home/li/projects/agentic-robotics/third_party/libero-pro/libero/libero")
cfg_file = cfg_dir / "config.yaml"
if not cfg_file.exists():
    cfg_file.write_text(
        f"benchmark_root: {libero_root}\n"
        f"bddl_files: {libero_root / 'bddl_files'}\n"
        f"init_states: {libero_root / 'init_files'}\n"
        f"datasets: {libero_root.parent / 'datasets'}\n"
        f"assets: {libero_root / 'assets'}\n",
        encoding="utf-8",
    )

from cap_harness.libero.adapter import LiberoAdapter
from cap_harness.libero.registry import LiberoSuiteRegistry
from cap_harness.providers.sam3.client import Sam3Provider
from cap_harness.providers.graspnet.client import GraspNetProvider
from cap_harness.providers.curobo.client import CuRoboProvider
from cap_harness.contracts import PointCloud, Pose, PlanningScene

reg = LiberoSuiteRegistry()
print("available_suites:", reg.available_suites)
tasks = [reg.resolve(f"libero_spatial:{i}") for i in range(10)]
print("libero_spatial count:", len(tasks))
for i in range(10):
    print(f"  [{i}] {tasks[i].task_ref}: {tasks[i].language}")

t0 = time.time()
adapter = LiberoAdapter(camera_height=240, camera_width=320)
obs = adapter.reset("libero_spatial:0", seed=1)
print(f"reset time: {time.time()-t0:.2f}s")
cam = obs.cameras["agentview"]
print("agentview rgb:", cam.rgb.shape, "depth_m:", cam.depth_m.shape,
      "depth range:", float(np.nanmin(cam.depth_m)), float(np.nanmax(cam.depth_m)))
print("tcp (robot_base):", obs.robot_state.end_effector_poses["primary"].position.tolist())
print("gripper:", obs.robot_state.gripper_positions)
print("joints:", obs.robot_state.joint_positions["primary"].tolist())
print("base_from_world:\n", np.round(adapter._base_from_world(), 4))
from scipy.spatial.transform import Rotation

def pose_to_matrix(pose):
    T = np.eye(4, dtype=np.float64)
    q = pose.quaternion_wxyz
    T[:3, :3] = Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()
    T[:3, 3] = pose.position
    return T

T_cam = pose_to_matrix(cam.camera_pose)
print("camera_pose frame:", cam.camera_pose.frame, "pos:", np.round(cam.camera_pose.position, 4).tolist())
print("camera_to_base:\n", np.round(T_cam, 4))
print("check_success:", adapter.check_success())

# Test SAM3 on LIBERO agentview
sam3 = Sam3Provider("http://127.0.0.1:8114", timeout_s=30, max_retries=0)
for q in ["black bowl", "plate", "ramekin", "black bowl between the plate and the ramekin"]:
    ts = time.time()
    res = sam3.segment_text(cam, q)
    if res.ok:
        info = []
        for s in res.segmentations:
            K = cam.intrinsics
            T = T_cam
            valid = np.isfinite(cam.depth_m) & (cam.depth_m > 0.05) & (cam.depth_m < 3.0) & s.mask
            ys, xs = np.nonzero(valid)
            if len(xs) > 10:
                z = cam.depth_m[valid]
                pts_cam = np.stack([(xs - K[0, 2]) * z / K[0, 0], (ys - K[1, 2]) * z / K[1, 1], z], axis=1)
                pts_base = pts_cam @ T[:3, :3].T + T[:3, 3]
                med = np.median(pts_base, axis=0)
                info.append(f"score={s.score:.2f} px={int(s.mask.sum())} base_xyz={np.round(med, 3).tolist()}")
        print(f"SAM3 '{q}' ({time.time()-ts:.2f}s): {len(res.segmentations)} masks -> {info}")
    else:
        print(f"SAM3 '{q}' FAILED: {res.error}")

# Test cuRobo planning to 12cm above first black bowl
res_bowl = sam3.segment_text(cam, "black bowl")
if res_bowl.ok and res_bowl.segmentations:
    mask = res_bowl.segmentations[0].mask
    K = cam.intrinsics
    T = T_cam
    valid_all = np.isfinite(cam.depth_m) & (cam.depth_m > 0.05) & (cam.depth_m < 3.0)
    ys, xs = np.nonzero(valid_all)
    z = cam.depth_m[valid_all]
    scene_cam = np.stack([(xs - K[0, 2]) * z / K[0, 0], (ys - K[1, 2]) * z / K[1, 1], z], axis=1)
    scene_base = scene_cam @ T[:3, :3].T + T[:3, 3]

    vb = valid_all & mask
    yb, xb = np.nonzero(vb)
    zb = cam.depth_m[vb]
    bowl_cam = np.stack([(xb - K[0, 2]) * zb / K[0, 0], (yb - K[1, 2]) * zb / K[1, 1], zb], axis=1)
    bowl_base = bowl_cam @ T[:3, :3].T + T[:3, 3]
    hi = np.quantile(bowl_base, 0.98, axis=0)
    lo = np.quantile(bowl_base, 0.02, axis=0)
    center = (lo + hi) / 2.0
    target_xyz = np.array([center[0], center[1], hi[2] + 0.12])
    print("bowl bbox base_frame:", np.round(lo, 3).tolist(), "to", np.round(hi, 3).tolist())

    # Test GraspNet
    tg = time.time()
    graspnet = GraspNetProvider("http://127.0.0.1:8115", timeout_s=30, max_retries=0)
    gres = graspnet.generate_grasps(
        PointCloud(bowl_cam, "camera"),
        scene_point_cloud=PointCloud(scene_cam[::4], "camera"),
        max_candidates=6,
    )
    print(f"GraspNet ({time.time()-tg:.2f}s): ok={gres.ok} count={len(gres.grasps) if gres.ok else 0} err={gres.error}")

    # Test cuRobo
    tc = time.time()
    curobo = CuRoboProvider("http://127.0.0.1:8118", timeout_s=60, max_retries=0, control_period_s=adapter.control_period_s)
    plan_res = curobo.plan_to_pose(
        obs.robot_state,
        Pose(target_xyz, np.array([0.0, 0.0, 1.0, 0.0]), "robot_base"),
        scene=PlanningScene(PointCloud(scene_base[::5], "robot_base"), voxel_size_m=0.015),
        context=adapter.get_planning_context(),
    )
    print(f"cuRobo ({time.time()-tc:.2f}s): ok={plan_res.ok} waypoints={len(plan_res.trajectory.joint_positions) if plan_res.ok and plan_res.trajectory else 0} err={plan_res.error}")
    if plan_res.ok and plan_res.trajectory is not None:
        exec_res = adapter.execute_trajectory(plan_res.trajectory)
        obs2 = adapter.get_observation()
        print("execute_trajectory ok:", exec_res.ok, "new tcp:", np.round(obs2.robot_state.end_effector_poses["primary"].position, 3).tolist())

adapter.close()
print("LIBERO_FULL_STACK_SMOKE_OK")
