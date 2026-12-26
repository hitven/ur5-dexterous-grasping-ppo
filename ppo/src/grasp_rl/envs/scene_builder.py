"""Build the fixed Isaac Gym scene for the UR5 wrist-hand stage-1 task."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from grasp_rl import specs


# Shape filters use Isaac Gym's overlap convention: two shapes collide only when
# their filter bitmasks have no common bit.
FILTER_HAND = 1 << 0
FILTER_ARM = 1 << 1
FILTER_BASE = 1 << 2

SHAPE_FILTER_HAND = FILTER_HAND | FILTER_ARM
SHAPE_FILTER_ARM = FILTER_ARM
SHAPE_FILTER_BASE = FILTER_BASE | FILTER_HAND | FILTER_ARM
SHAPE_FILTER_TABLE = FILTER_BASE
SHAPE_FILTER_CUBE = 0

BASE_BODY_NAMES = frozenset({"world", "base_link", "base", "base_link_inertia"})
ARM_BODY_NAMES = frozenset(
    {
        "shoulder_link",
        "upper_arm_link",
        "forearm_link",
        "wrist_1_link",
        "wrist_2_link",
        "wrist_3_link",
        "flange",
        "tool0",
        "ft_frame",
    }
)
HAND_BODY_NAMES = frozenset(
    {"hw_base_link", "hw_Link17", "hw_Link18", "hw_Link19", "hw_Link20"}
    | {f"hw_Link{i}" for i in range(1, 17)}
)

ARM_XYZ_JOINT_NAMES = frozenset({"shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint"})
ARM_WRIST_JOINT_NAMES = frozenset({"wrist_1_joint", "wrist_2_joint", "wrist_3_joint"})
WRIST_MODULE_JOINT_NAMES = frozenset({"joint17", "joint18", "joint19"})
HAND_JOINT_NAMES = frozenset(f"joint{i}" for i in range(1, 17))


def _vector3(value, name: str, positive: bool = False) -> tuple:
    array = np.asarray(value, dtype=np.float64)
    if array.shape != (3,) or not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be a finite 3-vector, got {value!r}")
    if positive and np.any(array <= 0.0):
        raise ValueError(f"{name} must be positive, got {value!r}")
    return tuple(float(item) for item in array)


def _quaternion4(value, name: str) -> tuple:
    array = np.asarray(value, dtype=np.float64)
    if array.shape != (4,) or not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be a finite xyzw quaternion, got {value!r}")
    norm = float(np.linalg.norm(array))
    if norm <= 1e-12:
        raise ValueError(f"{name} must have non-zero norm")
    return tuple(float(item) for item in array / norm)


def classify_robot_body(body_name: str) -> str:
    """Return 'base', 'arm', or 'hand' for a UR5 + wrist-hand rigid body."""
    if body_name in BASE_BODY_NAMES:
        return "base"
    if body_name in ARM_BODY_NAMES:
        return "arm"
    if body_name in HAND_BODY_NAMES:
        return "hand"
    raise ValueError(f"unclassified robot rigid body: {body_name}")


def robot_body_collision_filter(body_name: str) -> int:
    body_class = classify_robot_body(body_name)
    if body_class == "hand":
        return SHAPE_FILTER_HAND
    if body_class == "arm":
        return SHAPE_FILTER_ARM
    return SHAPE_FILTER_BASE


def robot_body_friction(body_name: str) -> float:
    return 1.0 if classify_robot_body(body_name) == "hand" else 0.5


def controller_group_name(joint_name: str) -> str:
    """Map a UR5 or hand DOF name to its controller parameter group."""
    if joint_name in ARM_XYZ_JOINT_NAMES:
        return "arm_xyz"
    if joint_name in ARM_WRIST_JOINT_NAMES:
        return "arm_wrist"
    if joint_name in WRIST_MODULE_JOINT_NAMES:
        return "wrist_module"
    if joint_name in HAND_JOINT_NAMES:
        return "finger"
    raise ValueError(f"unclassified robot joint: {joint_name}")


def collision_filters_overlap(filter_a: int, filter_b: int) -> bool:
    """True when Isaac Gym blocks collision because the filter bits overlap."""
    return (int(filter_a) & int(filter_b)) != 0


@dataclass(frozen=True)
class TableConfig:
    size_xyz: tuple
    center_xyz: tuple
    friction: float = 0.8
    restitution: float = 0.0

    def __post_init__(self):
        object.__setattr__(self, "size_xyz", _vector3(self.size_xyz, "table.size_xyz", positive=True))
        object.__setattr__(self, "center_xyz", _vector3(self.center_xyz, "table.center_xyz"))
        if self.friction < 0.0:
            raise ValueError("table.friction must be non-negative")
        if not (0.0 <= self.restitution <= 1.0):
            raise ValueError("table.restitution must be in [0, 1]")
        object.__setattr__(self, "friction", float(self.friction))
        object.__setattr__(self, "restitution", float(self.restitution))


@dataclass(frozen=True)
class CubeConfig:
    size_xyz: tuple
    mass: float
    initial_position_xyz: tuple
    initial_quaternion_xyzw: tuple
    friction: float = 1.0
    restitution: float = 0.0

    def __post_init__(self):
        object.__setattr__(self, "size_xyz", _vector3(self.size_xyz, "cube.size_xyz", positive=True))
        object.__setattr__(
            self, "initial_position_xyz", _vector3(self.initial_position_xyz, "cube.initial_position_xyz")
        )
        object.__setattr__(
            self,
            "initial_quaternion_xyzw",
            _quaternion4(self.initial_quaternion_xyzw, "cube.initial_quaternion_xyzw"),
        )
        if self.mass <= 0.0:
            raise ValueError("cube.mass must be positive")
        if self.friction < 0.0:
            raise ValueError("cube.friction must be non-negative")
        if not (0.0 <= self.restitution <= 1.0):
            raise ValueError("cube.restitution must be in [0, 1]")
        object.__setattr__(self, "mass", float(self.mass))
        object.__setattr__(self, "friction", float(self.friction))
        object.__setattr__(self, "restitution", float(self.restitution))


@dataclass(frozen=True)
class JointGainConfig:
    stiffness: float
    damping: float
    effort: float
    velocity: float
    armature: float

    def __post_init__(self):
        if self.stiffness < 0.0 or self.damping < 0.0 or self.armature < 0.0:
            raise ValueError("stiffness, damping, and armature must be non-negative")
        if self.effort <= 0.0 or self.velocity <= 0.0:
            raise ValueError("effort and velocity must be positive")
        for field in ("stiffness", "damping", "effort", "velocity", "armature"):
            object.__setattr__(self, field, float(getattr(self, field)))


@dataclass(frozen=True)
class ControllerConfig:
    arm_xyz: JointGainConfig
    arm_wrist: JointGainConfig
    wrist_module: JointGainConfig
    finger: JointGainConfig

    def for_joint(self, joint_name: str) -> JointGainConfig:
        return getattr(self, controller_group_name(joint_name))


@dataclass(frozen=True)
class SceneConfig:
    urdf_path: Path
    sim_dt: float
    gravity_xyz: tuple
    num_envs: int
    num_envs_per_row: int
    env_lower: tuple
    env_upper: tuple
    table: TableConfig
    cube: CubeConfig
    robot_position_xyz: tuple
    robot_quaternion_xyzw: tuple
    initial_q: tuple
    controller: ControllerConfig

    def __post_init__(self):
        object.__setattr__(self, "urdf_path", Path(self.urdf_path))
        object.__setattr__(self, "gravity_xyz", _vector3(self.gravity_xyz, "sim.gravity"))
        object.__setattr__(
            self, "robot_position_xyz", _vector3(self.robot_position_xyz, "robot.position_xyz")
        )
        object.__setattr__(
            self,
            "robot_quaternion_xyzw",
            _quaternion4(self.robot_quaternion_xyzw, "robot.quaternion_xyzw"),
        )
        object.__setattr__(self, "env_lower", _vector3(self.env_lower, "sim.env_lower"))
        object.__setattr__(self, "env_upper", _vector3(self.env_upper, "sim.env_upper"))
        if self.sim_dt <= 0.0:
            raise ValueError("sim.dt must be positive")
        if self.num_envs <= 0 or self.num_envs_per_row <= 0:
            raise ValueError("num_envs and num_envs_per_row must be positive")
        lower = np.asarray(self.env_lower)
        upper = np.asarray(self.env_upper)
        if np.any(upper <= lower):
            raise ValueError("sim.env_upper must exceed sim.env_lower on every axis")
        normalized_q = []
        seen = set()
        for item in self.initial_q:
            name, value = str(item[0]), float(item[1])
            if name in seen:
                raise ValueError(f"duplicate initial joint: {name}")
            if not math.isfinite(value):
                raise ValueError(f"initial joint value must be finite: {name}")
            seen.add(name)
            normalized_q.append((name, value))
        object.__setattr__(self, "initial_q", tuple(normalized_q))
        object.__setattr__(self, "sim_dt", float(self.sim_dt))
        object.__setattr__(self, "num_envs", int(self.num_envs))
        object.__setattr__(self, "num_envs_per_row", int(self.num_envs_per_row))

    @property
    def initial_q_dict(self) -> dict:
        return dict(self.initial_q)

    @classmethod
    def from_json(cls, path) -> "SceneConfig":
        config_path = Path(path).resolve()
        data = json.loads(config_path.read_text(encoding="utf-8"))
        if int(data.get("schema_version", 0)) != 1:
            raise ValueError(f"unsupported scene config schema: {data.get('schema_version')}")
        sim = data["sim"]
        num_envs = int(sim["num_envs"])
        per_row = sim.get("num_envs_per_row")
        if per_row is None:
            per_row = max(1, int(math.ceil(math.sqrt(num_envs))))

        table_data = data["table"]
        cube_data = data["cube"]
        robot_data = data["robot"]
        controller_data = data["controller"]

        def parse_gain(group_name: str) -> JointGainConfig:
            item = controller_data[group_name]
            return JointGainConfig(
                stiffness=item["stiffness"],
                damping=item["damping"],
                effort=item["effort"],
                velocity=item["velocity"],
                armature=item["armature"],
            )

        controller = ControllerConfig(
            arm_xyz=parse_gain("arm_xyz"),
            arm_wrist=parse_gain("arm_wrist"),
            wrist_module=parse_gain("wrist_module"),
            finger=parse_gain("finger"),
        )
        urdf_path = (config_path.parent / data["assets"]["robot_urdf"]).resolve()
        initial_q = tuple((str(name), float(value)) for name, value in robot_data["initial_q"].items())

        return cls(
            urdf_path=urdf_path,
            sim_dt=sim["dt"],
            gravity_xyz=sim["gravity"],
            num_envs=num_envs,
            num_envs_per_row=int(per_row),
            env_lower=sim["env_lower"],
            env_upper=sim["env_upper"],
            table=TableConfig(
                size_xyz=table_data["size_xyz"],
                center_xyz=table_data["center_xyz"],
                friction=table_data.get("friction", 0.8),
                restitution=table_data.get("restitution", 0.0),
            ),
            cube=CubeConfig(
                size_xyz=cube_data["size_xyz"],
                mass=cube_data["mass"],
                initial_position_xyz=cube_data["initial_position_xyz"],
                initial_quaternion_xyzw=cube_data["initial_quaternion_xyzw"],
                friction=cube_data.get("friction", 1.0),
                restitution=cube_data.get("restitution", 0.0),
            ),
            robot_position_xyz=robot_data["position_xyz"],
            robot_quaternion_xyzw=robot_data["quaternion_xyzw"],
            initial_q=initial_q,
            controller=controller,
        )


@dataclass
class SceneHandles:
    gym: object
    gymapi: object
    sim: object
    envs: tuple
    env_origins: np.ndarray
    table_actors: tuple
    robot_actors: tuple
    cube_actors: tuple
    table_actor_indices: np.ndarray
    robot_actor_indices: np.ndarray
    cube_actor_indices: np.ndarray
    table_body_indices: np.ndarray
    cube_body_indices: np.ndarray
    robot_body_indices: np.ndarray
    robot_local_body_indices: np.ndarray
    robot_local_body_index_by_name: dict
    table_local_body_index: int
    cube_local_body_index: int
    robot_body_names: tuple
    robot_dof_names: tuple
    dof_lower: np.ndarray
    dof_upper: np.ndarray
    dof_velocity_limits: np.ndarray
    initial_dof_positions: np.ndarray
    initial_dof_targets: np.ndarray
    initial_cube_pose: np.ndarray
    initial_cube_twist: np.ndarray
    cube_half_extents: np.ndarray
    num_envs: int
    num_dofs: int

    def close(self) -> None:
        if self.sim is not None:
            self.gym.destroy_sim(self.sim)
            self.sim = None


def _set_rigid_shape_material(gym, env, actor, friction: float, restitution: float, shape_filter: int) -> None:
    props = gym.get_actor_rigid_shape_properties(env, actor)
    if len(props) == 0:
        raise RuntimeError("actor has no rigid shapes")
    for prop in props:
        prop.friction = float(friction)
        prop.restitution = float(restitution)
        prop.filter = int(shape_filter)
    gym.set_actor_rigid_shape_properties(env, actor, props)


def _configure_robot_shapes(gym, env, actor, body_names) -> None:
    props = gym.get_actor_rigid_shape_properties(env, actor)
    shape_ranges = gym.get_actor_rigid_body_shape_indices(env, actor)
    if len(shape_ranges) != len(body_names):
        raise RuntimeError("robot body/shape mapping mismatch")
    for body_index, body_name in enumerate(body_names):
        friction = robot_body_friction(body_name)
        shape_filter = robot_body_collision_filter(body_name)
        shape_range = shape_ranges[body_index]
        start = int(shape_range.start)
        stop = start + int(shape_range.count)
        for shape_index in range(start, stop):
            prop = props[shape_index]
            prop.friction = friction
            prop.restitution = 0.0
            prop.filter = shape_filter
    gym.set_actor_rigid_shape_properties(env, actor, props)


def build_scene(
    config: SceneConfig, use_gpu: bool = True, use_gpu_pipeline: bool = False
) -> SceneHandles:
    """Create and initialize all environments in one Isaac Gym simulation."""
    if not isinstance(config, SceneConfig):
        raise TypeError("config must be a SceneConfig")
    urdf_path = config.urdf_path.resolve()
    if not urdf_path.is_file():
        raise FileNotFoundError(f"robot URDF not found: {urdf_path}")

    try:
        from isaacgym import gymapi, gymtorch
    except Exception as exc:
        raise RuntimeError("Isaac Gym is not importable in this Python environment") from exc

    gym = gymapi.acquire_gym()
    sim = None
    try:
        sim_params = gymapi.SimParams()
        sim_params.dt = config.sim_dt
        sim_params.gravity = gymapi.Vec3(*config.gravity_xyz)
        sim_params.up_axis = gymapi.UP_AXIS_Z
        sim_params.use_gpu_pipeline = bool(use_gpu_pipeline)
        sim_params.physx.use_gpu = bool(use_gpu)

        sim = gym.create_sim(0, 0, gymapi.SIM_PHYSX, sim_params)
        if sim is None:
            raise RuntimeError("Isaac Gym failed to create the simulation")

        plane_params = gymapi.PlaneParams()
        plane_params.normal = gymapi.Vec3(0.0, 0.0, 1.0)
        gym.add_ground(sim, plane_params)

        table_opts = gymapi.AssetOptions()
        table_opts.fix_base_link = True
        table_opts.disable_gravity = True
        table_asset = gym.create_box(sim, *config.table.size_xyz, table_opts)
        if table_asset is None:
            raise RuntimeError("failed to create table asset")

        cube_volume = float(np.prod(np.asarray(config.cube.size_xyz, dtype=np.float64)))
        cube_opts = gymapi.AssetOptions()
        cube_opts.density = config.cube.mass / cube_volume
        cube_opts.fix_base_link = False
        cube_opts.disable_gravity = False
        cube_asset = gym.create_box(sim, *config.cube.size_xyz, cube_opts)
        if cube_asset is None:
            raise RuntimeError("failed to create cube asset")

        robot_opts = gymapi.AssetOptions()
        robot_opts.fix_base_link = True
        robot_opts.disable_gravity = False
        robot_opts.collapse_fixed_joints = False
        robot_opts.default_dof_drive_mode = int(gymapi.DOF_MODE_POS)
        robot_asset = gym.load_asset(sim, str(urdf_path.parent), urdf_path.name, robot_opts)
        if robot_asset is None:
            raise RuntimeError(f"failed to load robot URDF: {urdf_path}")

        dof_names = tuple(str(name) for name in gym.get_asset_dof_names(robot_asset))
        robot_body_names = tuple(str(name) for name in gym.get_asset_rigid_body_names(robot_asset))
        missing_action_joints = [name for name in specs.FULL_ACTION_JOINTS if name not in dof_names]
        if missing_action_joints:
            raise ValueError(f"action joints missing from URDF: {missing_action_joints}")
        for body_name in robot_body_names:
            classify_robot_body(body_name)
        for dof_name in dof_names:
            controller_group_name(dof_name)

        dof_props = gym.get_asset_dof_properties(robot_asset)
        prop_fields = set(dof_props.dtype.names or ())
        for index, joint_name in enumerate(dof_names):
            gain = config.controller.for_joint(joint_name)
            dof_props["driveMode"][index] = int(gymapi.DOF_MODE_POS)
            dof_props["stiffness"][index] = gain.stiffness
            dof_props["damping"][index] = gain.damping
            if "velocity" in prop_fields:
                dof_props["velocity"][index] = gain.velocity
            if "effort" in prop_fields:
                dof_props["effort"][index] = gain.effort
            elif "maxForce" in prop_fields:
                dof_props["maxForce"][index] = gain.effort
            else:
                raise RuntimeError("DOF properties expose neither effort nor maxForce")
            if "armature" in prop_fields:
                dof_props["armature"][index] = gain.armature
            if "friction" in prop_fields:
                dof_props["friction"][index] = 0.001

        dof_lower = np.asarray(dof_props["lower"], dtype=np.float64).copy()
        dof_upper = np.asarray(dof_props["upper"], dtype=np.float64).copy()
        dof_velocity_limits = np.asarray(dof_props["velocity"], dtype=np.float64).copy()
        dof_index = {name: index for index, name in enumerate(dof_names)}

        initial_dof_positions = np.zeros(len(dof_names), dtype=np.float64)
        initial_q_map = config.initial_q_dict
        missing_initial_joints = [name for name in specs.FULL_ACTION_JOINTS if name not in initial_q_map]
        if missing_initial_joints:
            raise ValueError(f"initial_q missing action joints: {missing_initial_joints}")
        for name, value in config.initial_q:
            if name not in dof_index:
                raise ValueError(f"unknown initial joint: {name}")
            index = dof_index[name]
            if value < dof_lower[index] - 1e-6 or value > dof_upper[index] + 1e-6:
                raise ValueError(
                    f"initial joint {name}={value} outside limits [{dof_lower[index]}, {dof_upper[index]}]"
                )
            initial_dof_positions[index] = value

        num_envs = config.num_envs
        envs = []
        table_actors = []
        robot_actors = []
        cube_actors = []
        env_origins = np.zeros((num_envs, 3), dtype=np.float64)
        env_lower = gymapi.Vec3(*config.env_lower)
        env_upper = gymapi.Vec3(*config.env_upper)
        table_pose = gymapi.Transform(p=gymapi.Vec3(*config.table.center_xyz))
        robot_pose = gymapi.Transform(
            p=gymapi.Vec3(*config.robot_position_xyz),
            r=gymapi.Quat(*config.robot_quaternion_xyzw),
        )
        cube_pose = gymapi.Transform(
            p=gymapi.Vec3(*config.cube.initial_position_xyz),
            r=gymapi.Quat(*config.cube.initial_quaternion_xyzw),
        )

        for env_index in range(num_envs):
            env = gym.create_env(sim, env_lower, env_upper, config.num_envs_per_row)
            if env is None:
                raise RuntimeError("Isaac Gym failed to create an environment")
            envs.append(env)
            origin = gym.get_env_origin(env)
            env_origins[env_index] = [origin.x, origin.y, origin.z]

            table_actor = gym.create_actor(env, table_asset, table_pose, "table", 0, 0)
            robot_actor = gym.create_actor(env, robot_asset, robot_pose, "robot", 0, 0)
            cube_actor = gym.create_actor(env, cube_asset, cube_pose, "cube", 0, 0)
            if table_actor is None or robot_actor is None or cube_actor is None:
                raise RuntimeError("failed to create scene actors")
            table_actors.append(table_actor)
            robot_actors.append(robot_actor)
            cube_actors.append(cube_actor)

            gym.set_actor_dof_properties(env, robot_actor, dof_props)
            _set_rigid_shape_material(
                gym,
                env,
                table_actor,
                config.table.friction,
                config.table.restitution,
                SHAPE_FILTER_TABLE,
            )
            _configure_robot_shapes(gym, env, robot_actor, robot_body_names)
            _set_rigid_shape_material(
                gym,
                env,
                cube_actor,
                config.cube.friction,
                config.cube.restitution,
                SHAPE_FILTER_CUBE,
            )

        gym.prepare_sim(sim)

        table_actor_indices = np.empty(num_envs, dtype=np.int64)
        robot_actor_indices = np.empty(num_envs, dtype=np.int64)
        cube_actor_indices = np.empty(num_envs, dtype=np.int64)
        table_body_indices = np.empty(num_envs, dtype=np.int64)
        cube_body_indices = np.empty(num_envs, dtype=np.int64)
        robot_body_indices = np.empty((num_envs, len(robot_body_names)), dtype=np.int64)
        for env_index, env in enumerate(envs):
            table_actor_indices[env_index] = gym.get_actor_index(
                env, table_actors[env_index], gymapi.DOMAIN_SIM
            )
            robot_actor_indices[env_index] = gym.get_actor_index(
                env, robot_actors[env_index], gymapi.DOMAIN_SIM
            )
            cube_actor_indices[env_index] = gym.get_actor_index(
                env, cube_actors[env_index], gymapi.DOMAIN_SIM
            )
            table_body_indices[env_index] = gym.get_actor_rigid_body_index(
                env, table_actors[env_index], 0, gymapi.DOMAIN_SIM
            )
            cube_body_indices[env_index] = gym.get_actor_rigid_body_index(
                env, cube_actors[env_index], 0, gymapi.DOMAIN_SIM
            )
            for body_index in range(len(robot_body_names)):
                robot_body_indices[env_index, body_index] = gym.get_actor_rigid_body_index(
                    env, robot_actors[env_index], body_index, gymapi.DOMAIN_SIM
                )

        robot_local_body_indices = np.asarray(
            [
                gym.get_actor_rigid_body_index(envs[0], robot_actors[0], body_index, gymapi.DOMAIN_ENV)
                for body_index in range(len(robot_body_names))
            ],
            dtype=np.int64,
        )
        robot_local_body_index_by_name = {
            name: int(robot_local_body_indices[index]) for index, name in enumerate(robot_body_names)
        }
        table_local_body_index = int(
            gym.get_actor_rigid_body_index(envs[0], table_actors[0], 0, gymapi.DOMAIN_ENV)
        )
        cube_local_body_index = int(
            gym.get_actor_rigid_body_index(envs[0], cube_actors[0], 0, gymapi.DOMAIN_ENV)
        )

        dof_state_flat = gymtorch.wrap_tensor(gym.acquire_dof_state_tensor(sim))
        dof_state = dof_state_flat.view(num_envs, len(dof_names), 2)
        q_init_tensor = dof_state_flat.new_tensor(initial_dof_positions)
        dof_state[:, :, 0] = q_init_tensor
        dof_state[:, :, 1] = 0.0
        gym.set_dof_state_tensor(sim, gymtorch.unwrap_tensor(dof_state_flat))

        target_tensor = q_init_tensor.view(1, -1).repeat(num_envs, 1).contiguous()
        gym.set_dof_position_target_tensor(sim, gymtorch.unwrap_tensor(target_tensor))

        initial_cube_pose = np.asarray(
            list(config.cube.initial_position_xyz) + list(config.cube.initial_quaternion_xyzw),
            dtype=np.float32,
        )
        return SceneHandles(
            gym=gym,
            gymapi=gymapi,
            sim=sim,
            envs=tuple(envs),
            env_origins=env_origins,
            table_actors=tuple(table_actors),
            robot_actors=tuple(robot_actors),
            cube_actors=tuple(cube_actors),
            table_actor_indices=table_actor_indices,
            robot_actor_indices=robot_actor_indices,
            cube_actor_indices=cube_actor_indices,
            table_body_indices=table_body_indices,
            cube_body_indices=cube_body_indices,
            robot_body_indices=robot_body_indices,
            robot_local_body_indices=robot_local_body_indices,
            robot_local_body_index_by_name=robot_local_body_index_by_name,
            table_local_body_index=table_local_body_index,
            cube_local_body_index=cube_local_body_index,
            robot_body_names=robot_body_names,
            robot_dof_names=dof_names,
            dof_lower=dof_lower,
            dof_upper=dof_upper,
            dof_velocity_limits=dof_velocity_limits,
            initial_dof_positions=initial_dof_positions.astype(np.float32),
            initial_dof_targets=initial_dof_positions.astype(np.float32),
            initial_cube_pose=initial_cube_pose,
            initial_cube_twist=np.zeros(6, dtype=np.float32),
            cube_half_extents=np.asarray(config.cube.size_xyz, dtype=np.float64) * 0.5,
            num_envs=num_envs,
            num_dofs=len(dof_names),
        )
    except Exception:
        if sim is not None:
            gym.destroy_sim(sim)
        raise