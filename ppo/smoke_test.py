#!/usr/bin/env python3
"""Minimal Isaac Gym smoke, pose, and mimic probe for the UR5 + wrist-hand scene."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


ARM_XYZ = {"shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint"}
ARM_WRIST = {"wrist_1_joint", "wrist_2_joint", "wrist_3_joint"}
WRIST_MODULE = {"joint17", "joint18", "joint19"}

PALM_LOCAL = np.array([0.0145, -0.008, 0.167], dtype=float)
FINGERTIP_LOCAL = {
    "hw_Link9": np.array([0.0052, 0.011, 0.014], dtype=float),
    "hw_Link10": np.array([0.0052, 0.011, 0.014], dtype=float),
    "hw_Link11": np.array([0.0052, 0.011, 0.014], dtype=float),
    "hw_Link12": np.array([0.0052, 0.011, 0.014], dtype=float),
    "hw_Link16": np.array([0.0046, 0.011, -0.014], dtype=float),
}
MIMIC_PAIRS = [
    ("joint1", "joint3"),
    ("joint5", "joint3"),
    ("joint9", "joint3"),
    ("joint2", "joint3"),
    ("joint6", "joint3"),
    ("joint10", "joint3"),
    ("joint7", "joint3"),
    ("joint11", "joint3"),
    ("joint8", "joint4"),
    ("joint12", "joint4"),
    ("joint15", "joint14"),
    ("joint16", "joint14"),
]


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def quat_xyzw_to_matrix(q: np.ndarray) -> np.ndarray:
    x, y, z, w = q
    n = x * x + y * y + z * z + w * w
    s = 2.0 / n if n > 0.0 else 0.0
    return np.array(
        [
            [1.0 - s * (y * y + z * z), s * (x * y - z * w), s * (x * z + y * w)],
            [s * (x * y + z * w), 1.0 - s * (x * x + z * z), s * (y * z - x * w)],
            [s * (x * z - y * w), s * (y * z + x * w), 1.0 - s * (x * x + y * y)],
        ],
        dtype=float,
    )


def point_box_surface_distance(point: np.ndarray, center: np.ndarray, rotation: np.ndarray, half: np.ndarray) -> float:
    local = rotation.T @ (point - center)
    outside = np.maximum(np.abs(local) - half, 0.0)
    return float(np.linalg.norm(outside))


def ray_box_distance(origin: np.ndarray, direction: np.ndarray, center: np.ndarray, rotation: np.ndarray, half: np.ndarray, max_dist: float) -> float:
    o = rotation.T @ (origin - center)
    d = rotation.T @ direction
    t_min, t_max = 0.0, max_dist
    for axis in range(3):
        if abs(d[axis]) < 1e-10:
            if o[axis] < -half[axis] or o[axis] > half[axis]:
                return max_dist
            continue
        t1 = (-half[axis] - o[axis]) / d[axis]
        t2 = (half[axis] - o[axis]) / d[axis]
        lo, hi = min(t1, t2), max(t1, t2)
        t_min = max(t_min, lo)
        t_max = min(t_max, hi)
        if t_min > t_max:
            return max_dist
    return float(np.clip(t_min, 0.0, max_dist))


def controller_group(joint_name: str, controller: dict) -> tuple[str, dict]:
    if joint_name in ARM_XYZ:
        return "arm_xyz", controller["arm_xyz"]
    if joint_name in ARM_WRIST:
        return "arm_wrist", controller["arm_wrist"]
    if joint_name in WRIST_MODULE:
        return "wrist_module", controller["wrist_module"]
    return "finger", controller["finger"]


def apply_shape_material(gym, env, actor, friction: float, restitution: float) -> None:
    props = gym.get_actor_rigid_shape_properties(env, actor)
    for prop in props:
        prop.friction = float(friction)
        prop.restitution = float(restitution)
    gym.set_actor_rigid_shape_properties(env, actor, props)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(Path(__file__).with_name("smoke_config.json")))
    parser.add_argument("--viewer", action="store_true")
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--mimic-probe", action="store_true")
    args = parser.parse_args()

    config_path = Path(args.config).resolve()
    cfg = read_json(config_path)
    base_dir = Path(__file__).resolve().parent
    asset_dir = base_dir.parent

    urdf_path = (base_dir / cfg["paths"]["urdf"]).resolve()
    action_path = (base_dir / cfg["paths"]["action_space"]).resolve()
    report_path = (base_dir / cfg["paths"]["report"]).resolve()
    sensor_path = asset_dir / "grasp_generation" / "mjcf" / "palm_sensors_hw.json"
    action_cfg = read_json(action_path)
    action_joints = [item["joint"] for item in action_cfg["actions"]]

    try:
        from isaacgym import gymapi, gymtorch
        import torch
    except Exception as exc:
        print("DEPENDENCY_ERROR: cannot import torch or isaacgym.")
        print(f"detail: {type(exc).__name__}: {exc}")
        print("Run this script inside the WSL Isaac Gym Python environment.")
        return 2

    if not torch.cuda.is_available():
        print("CUDA_ERROR: PyTorch CUDA GPU is unavailable.")
        return 2
    if not urdf_path.is_file():
        print(f"ASSET_ERROR: URDF not found: {urdf_path}")
        return 2
    if not sensor_path.is_file():
        print(f"ASSET_ERROR: palm sensor file not found: {sensor_path}")
        return 2

    palm_sensor_points = np.asarray(read_json(sensor_path)["Link20"], dtype=float)
    device = torch.device("cuda:0")
    gym = gymapi.acquire_gym()

    sim_params = gymapi.SimParams()
    sim_params.dt = float(cfg["sim"]["dt"])
    sim_params.gravity = gymapi.Vec3(*cfg["sim"]["gravity"])
    sim_params.up_axis = gymapi.UP_AXIS_Z
    sim_params.use_gpu_pipeline = True
    sim_params.physx.use_gpu = True

    sim = gym.create_sim(0, 0, gymapi.SIM_PHYSX, sim_params)
    if sim is None:
        print("SIM_ERROR: create_sim failed")
        return 2

    plane_params = gymapi.PlaneParams()
    plane_params.normal = gymapi.Vec3(0.0, 0.0, 1.0)
    gym.add_ground(sim, plane_params)

    table_cfg = cfg["table"]
    cube_cfg = cfg["cube"]

    table_opts = gymapi.AssetOptions()
    table_opts.fix_base_link = True
    table_opts.disable_gravity = True
    table_asset = gym.create_box(sim, *table_cfg["size_xyz"], table_opts)

    cube_opts = gymapi.AssetOptions()
    cube_opts.density = float(cube_cfg["density"])
    cube_opts.fix_base_link = False
    cube_opts.disable_gravity = False
    cube_asset = gym.create_box(sim, *cube_cfg["size_xyz"], cube_opts)

    robot_opts = gymapi.AssetOptions()
    robot_opts.fix_base_link = True
    robot_opts.disable_gravity = False
    robot_opts.collapse_fixed_joints = False
    robot_opts.default_dof_drive_mode = int(gymapi.DOF_MODE_POS)
    if hasattr(robot_opts, "enable_self_collisions"):
        robot_opts.enable_self_collisions = False
    robot_asset = gym.load_asset(sim, str(urdf_path.parent), urdf_path.name, robot_opts)
    if robot_asset is None:
        print(f"ASSET_ERROR: Isaac Gym could not load URDF: {urdf_path}")
        return 2

    dof_names = list(gym.get_asset_dof_names(robot_asset))
    body_names = list(gym.get_asset_rigid_body_names(robot_asset))
    num_dof = gym.get_asset_dof_count(robot_asset)
    missing_action_joints = [name for name in action_joints if name not in dof_names]
    passive_joints = [name for name in dof_names if name not in action_joints]

    dof_props = gym.get_asset_dof_properties(robot_asset)
    prop_fields = set(dof_props.dtype.names or ())
    for idx, name in enumerate(dof_names):
        _, gain_cfg = controller_group(name, cfg["controller"])
        dof_props["driveMode"][idx] = int(gymapi.DOF_MODE_POS)
        dof_props["stiffness"][idx] = float(gain_cfg["stiffness"])
        dof_props["damping"][idx] = float(gain_cfg["damping"])
        if "velocity" in prop_fields:
            dof_props["velocity"][idx] = float(gain_cfg["velocity"])
        if "effort" in prop_fields:
            dof_props["effort"][idx] = float(gain_cfg["effort"])
        elif "maxForce" in prop_fields:
            dof_props["maxForce"][idx] = float(gain_cfg["effort"])
        if "armature" in prop_fields:
            dof_props["armature"][idx] = float(gain_cfg["armature"])
        if "friction" in prop_fields:
            dof_props["friction"][idx] = 0.001

    env_lower = gymapi.Vec3(-2.0, -2.0, 0.0)
    env_upper = gymapi.Vec3(2.0, 2.0, 2.0)
    env = gym.create_env(sim, env_lower, env_upper, 1)

    table_pose = gymapi.Transform(p=gymapi.Vec3(*table_cfg["center_xyz"]))
    table_actor = gym.create_actor(env, table_asset, table_pose, "table", 0, 0)
    apply_shape_material(gym, env, table_actor, table_cfg["friction"], table_cfg["restitution"])

    robot_pose = gymapi.Transform(p=gymapi.Vec3(*cfg["robot"]["pos_xyz"]), r=gymapi.Quat(*cfg["robot"].get("rot_quat_xyzw", [0, 0, 0, 1])))
    robot_actor = gym.create_actor(env, robot_asset, robot_pose, "robot", 0, 0)
    gym.set_actor_dof_properties(env, robot_actor, dof_props)

    cube_pose = gymapi.Transform(p=gymapi.Vec3(*cube_cfg["center_xyz"]), r=gymapi.Quat(0, 0, 0, 1))
    cube_actor = gym.create_actor(env, cube_asset, cube_pose, "cube", 0, 0)
    apply_shape_material(gym, env, cube_actor, cube_cfg["friction"], cube_cfg["restitution"])

    gym.prepare_sim(sim)

    viewer = None
    if args.viewer:
        try:
            viewer = gym.create_viewer(sim, gymapi.CameraProperties())
        except Exception as exc:
            print(f"VIEWER_WARNING: {type(exc).__name__}: {exc}")
        if viewer is None:
            print("VIEWER_WARNING: viewer unavailable; continuing headless.")
        else:
            cam_pos = gymapi.Vec3(1.8, -2.2, 1.6)
            cam_target = gymapi.Vec3(0.0, 0.0, 0.9)
            gym.viewer_camera_look_at(viewer, None, cam_pos, cam_target)

    dof_state_tensor = gymtorch.wrap_tensor(gym.acquire_dof_state_tensor(sim))
    actor_root_state = gymtorch.wrap_tensor(gym.acquire_actor_root_state_tensor(sim))
    rigid_body_state = gymtorch.wrap_tensor(gym.acquire_rigid_body_state_tensor(sim))
    dof_state = dof_state_tensor.view(1, num_dof, 2)

    dof_index = {name: i for i, name in enumerate(dof_names)}
    q_init = torch.zeros(num_dof, dtype=torch.float32, device=device)
    for name, value in cfg["robot"]["initial_q"].items():
        if name in dof_index:
            q_init[dof_index[name]] = float(value)
    dof_state[:, :, 0] = q_init.unsqueeze(0)
    dof_state[:, :, 1] = 0.0
    gym.set_dof_state_tensor(sim, gymtorch.unwrap_tensor(dof_state_tensor))

    targets = q_init.unsqueeze(0).contiguous()
    gym.set_dof_position_target_tensor(sim, gymtorch.unwrap_tensor(targets))

    def collect_pose_snapshot() -> dict:
        gym.refresh_actor_root_state_tensor(sim)
        gym.refresh_rigid_body_state_tensor(sim)
        rb = rigid_body_state.view(-1, 13).detach().cpu().numpy()
        roots = actor_root_state.detach().cpu().numpy()
        cube_pos = roots[2, 0:3]
        cube_rot = quat_xyzw_to_matrix(roots[2, 3:7])
        cube_half = np.asarray(cube_cfg["size_xyz"], dtype=float) * 0.5

        def link_pose(name: str):
            idx = gym.find_actor_rigid_body_index(env, robot_actor, name, gymapi.DOMAIN_SIM)
            state = rb[idx]
            return state[0:3], state[3:7]

        palm_pos, palm_quat = link_pose("hw_Link20")
        palm_rot = quat_xyzw_to_matrix(palm_quat)
        palm_world = palm_pos + palm_rot @ PALM_LOCAL
        palm_normal = palm_rot @ np.array([1.0, 0.0, 0.0])
        sensor_world = palm_pos[None, :] + (palm_rot @ palm_sensor_points.T).T
        sensor_distances = [
            ray_box_distance(origin, palm_normal, cube_pos, cube_rot, cube_half, 0.10)
            for origin in sensor_world
        ]
        finger_distances = {}
        fingertip_positions = {}
        for link_name, local_point in FINGERTIP_LOCAL.items():
            pos, quat = link_pose(link_name)
            world = pos + quat_xyzw_to_matrix(quat) @ local_point
            fingertip_positions[link_name] = world.tolist()
            finger_distances[link_name] = point_box_surface_distance(world, cube_pos, cube_rot, cube_half)
        palm_distance = point_box_surface_distance(palm_world, cube_pos, cube_rot, cube_half)
        link_poses = {}
        for name in body_names:
            pos, quat = link_pose(name)
            link_poses[name] = {"position": pos.tolist(), "quaternion": quat.tolist()}
        return {
            "robot_link_poses": link_poses,
            "tool0_position": link_pose("tool0")[0].tolist(),
            "hw_base_link_position": link_pose("hw_base_link")[0].tolist(),
            "palm_link_position": palm_pos.tolist(),
            "palm_reference_world": palm_world.tolist(),
            "palm_normal_world": palm_normal.tolist(),
            "cube_position": cube_pos.tolist(),
            "palm_surface_distance_m": palm_distance,
            "fingertip_positions_world": fingertip_positions,
            "fingertip_surface_distances_m": finger_distances,
            "d_hand_m": 0.4 * palm_distance + 0.6 * float(np.mean(list(finger_distances.values()))),
            "proximity_distances_m": sensor_distances,
            "proximity_min_m": float(np.min(sensor_distances)),
            "proximity_max_m": float(np.max(sensor_distances)),
        }

    steps = int(args.steps if args.steps is not None else cfg["sim"]["steps"])
    initial_pose = None
    for step_idx in range(steps):
        gym.simulate(sim)
        gym.fetch_results(sim, True)
        if step_idx == 0:
            initial_pose = collect_pose_snapshot()
        if viewer is not None:
            gym.step_graphics(sim)
            gym.draw_viewer(viewer, sim, False)
            gym.sync_frame_time(sim)

    gym.refresh_dof_state_tensor(sim)
    gym.refresh_actor_root_state_tensor(sim)
    gym.refresh_rigid_body_state_tensor(sim)

    final_q = dof_state[0, :, 0].detach().cpu()
    final_dq = dof_state[0, :, 1].detach().cpu()
    joint_error = final_q - q_init.detach().cpu()
    roots = actor_root_state.detach().cpu()
    cube_state = roots[2].tolist()
    cube_velocity = cube_state[7:10]
    cube_angular_velocity = cube_state[10:13]

    cube_props = gym.get_actor_rigid_body_properties(env, cube_actor)
    table_props = gym.get_actor_rigid_body_properties(env, table_actor)
    report = {
        "urdf": str(urdf_path),
        "cube_mass": float(sum(prop.mass for prop in cube_props)),
        "table_mass": float(sum(prop.mass for prop in table_props)),
        "num_dofs": num_dof,
        "dof_names": dof_names,
        "action_joints_missing": missing_action_joints,
        "passive_joints": passive_joints,
        "num_rigid_bodies": len(body_names),
        "rigid_body_names": body_names,
        "dof_property_fields": sorted(prop_fields),
        "initial_pose": initial_pose,
        "initial_targets": {name: float(q_init[i].item()) for i, name in enumerate(dof_names)},
        "final_positions": {name: float(final_q[i].item()) for i, name in enumerate(dof_names)},
        "final_velocities": {name: float(final_dq[i].item()) for i, name in enumerate(dof_names)},
        "max_abs_joint_target_error": float(joint_error.abs().max().item()),
        "cube_position": cube_state[0:3],
        "cube_quaternion": cube_state[3:7],
        "cube_linear_velocity": cube_velocity,
        "cube_angular_velocity": cube_angular_velocity,
        "steps": steps,
    }

    if args.mimic_probe:
        probe_targets = q_init.clone().unsqueeze(0)
        probe_values = {"joint3": 0.25, "joint4": 0.20, "joint14": 0.15, "joint13": 0.10}
        for name, value in probe_values.items():
            probe_targets[0, dof_index[name]] = float(value)
        gym.set_dof_position_target_tensor(sim, gymtorch.unwrap_tensor(probe_targets.contiguous()))
        for _ in range(120):
            gym.simulate(sim)
            gym.fetch_results(sim, True)
        gym.refresh_dof_state_tensor(sim)
        probe_q = dof_state[0, :, 0].detach().cpu().numpy()
        mimic_errors = []
        mimic_rows = {}
        for child, master in MIMIC_PAIRS:
            error = float(probe_q[dof_index[child]] - probe_q[dof_index[master]])
            mimic_errors.append(abs(error))
            mimic_rows[child] = {
                "master": master,
                "child_position": float(probe_q[dof_index[child]]),
                "master_position": float(probe_q[dof_index[master]]),
                "error": error,
            }
        probe_max_error = max(mimic_errors)
        report["mimic_probe"] = {
            "steps": 120,
            "active_targets": probe_values,
            "passive_targets_left_at": 0.0,
            "pairs": mimic_rows,
            "max_abs_follow_error": probe_max_error,
            "mimic_follows_without_explicit_drive": bool(probe_max_error < 0.03),
        }
        explicit_targets = probe_targets.clone()
        for child, master in MIMIC_PAIRS:
            explicit_targets[0, dof_index[child]] = probe_values[master]
        gym.set_dof_position_target_tensor(sim, gymtorch.unwrap_tensor(explicit_targets.contiguous()))
        for _ in range(120):
            gym.simulate(sim)
            gym.fetch_results(sim, True)
        gym.refresh_dof_state_tensor(sim)
        explicit_q = dof_state[0, :, 0].detach().cpu().numpy()
        explicit_rows = {}
        explicit_errors = []
        for child, master in MIMIC_PAIRS:
            error = float(explicit_q[dof_index[child]] - explicit_q[dof_index[master]])
            explicit_errors.append(abs(error))
            explicit_rows[child] = {
                "master": master,
                "child_position": float(explicit_q[dof_index[child]]),
                "master_position": float(explicit_q[dof_index[master]]),
                "error": error,
            }
        report["mimic_probe"]["explicit_coupling"] = {
            "steps": 120,
            "pairs": explicit_rows,
            "max_abs_follow_error": max(explicit_errors),
            "follows_with_explicit_targets": bool(max(explicit_errors) < 0.03),
        }

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("SMOKE_REPORT_WRITTEN:", report_path)
    print("DOF_COUNT:", num_dof)
    print("MISSING_ACTION_JOINTS:", missing_action_joints)
    print("PASSIVE_JOINT_COUNT:", len(passive_joints))
    print("RIGID_BODY_COUNT:", len(body_names))
    print("MAX_JOINT_TARGET_ERROR:", report["max_abs_joint_target_error"])
    print("CUBE_POSITION:", report["cube_position"])
    print("CUBE_LINEAR_VELOCITY:", cube_velocity)
    if initial_pose is not None:
        print("INITIAL_PALM_SURFACE_DISTANCE:", initial_pose["palm_surface_distance_m"])
        print("INITIAL_D_HAND:", initial_pose["d_hand_m"])
        print("INITIAL_PROXIMITY_MIN_UNCLIPPED:", initial_pose["proximity_min_m"])
    if "mimic_probe" in report:
        print("MIMIC_MAX_FOLLOW_ERROR:", report["mimic_probe"]["max_abs_follow_error"])
        print("MIMIC_FOLLOWS:", report["mimic_probe"]["mimic_follows_without_explicit_drive"])
        print("EXPLICIT_COUPLING_MAX_ERROR:", report["mimic_probe"]["explicit_coupling"]["max_abs_follow_error"])
        print("EXPLICIT_COUPLING_FOLLOWS:", report["mimic_probe"]["explicit_coupling"]["follows_with_explicit_targets"])

    if viewer is not None:
        gym.destroy_viewer(viewer)
    gym.destroy_sim(sim)
    return 0


if __name__ == "__main__":
    sys.exit(main())