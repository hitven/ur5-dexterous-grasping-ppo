"""Stable-Baselines3 VecEnv adapter for the UR5 wrist-hand Isaac Gym task."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, fields, replace
from pathlib import Path

import numpy as np

from grasp_rl import specs
from grasp_rl.envs.action_mapper import ActionMapper
from grasp_rl.envs.contact_monitor import ContactMonitor
from grasp_rl.envs.observation_builder import ObservationBuilder, ObservationInputs
from grasp_rl.envs.reward import RewardConfig, RewardFunction, RewardInputs
from grasp_rl.envs.scene_builder import SceneConfig, build_scene, classify_robot_body
from grasp_rl.envs.termination import TerminationConfig, TerminationManager
from grasp_rl.geometry import palm_box_alignment_and_distance
from grasp_rl.quaternion import quat_xyzw_to_matrix
from grasp_rl.sensors.proximity import PalmProximitySensor

# Isaac Gym must be imported before PyTorch (which stable-baselines3 imports).
try:
    import isaacgym as _isaacgym  # noqa: F401
    from isaacgym import gymtorch as _isaac_gymtorch

    _ISAACGYM_IMPORTABLE = True
except Exception:
    _isaac_gymtorch = None
    _ISAACGYM_IMPORTABLE = False

try:
    from gymnasium import spaces
    from stable_baselines3.common.vec_env import VecEnv

    _HAS_SB3 = True
except ImportError:
    spaces = None
    VecEnv = object
    _HAS_SB3 = False


PALM_BODY_NAME = "hw_Link20"
TOOL0_BODY_NAME = "tool0"
PALM_REFERENCE_LOCAL = np.array([0.0145, -0.008, 0.167], dtype=np.float64)
PALM_NORMAL_LOCAL = np.array([1.0, 0.0, 0.0], dtype=np.float64)
DEFAULT_FINGERTIP_LINKS = (
    ("little", "hw_Link9"),
    ("ring", "hw_Link10"),
    ("middle", "hw_Link11"),
    ("index", "hw_Link12"),
    ("thumb", "hw_Link16"),
)
DEFAULT_FINGERTIP_PAD_LOCAL = {
    "little": np.array([0.0052, 0.011, 0.014], dtype=np.float64),
    "ring": np.array([0.0052, 0.011, 0.014], dtype=np.float64),
    "middle": np.array([0.0052, 0.011, 0.014], dtype=np.float64),
    "index": np.array([0.0052, 0.011, 0.014], dtype=np.float64),
    "thumb": np.array([0.0046, 0.011, -0.014], dtype=np.float64),
}


@dataclass(frozen=True)
class ContactSettings:
    finger_force_threshold: float = 0.5
    hand_table_force_threshold: float = 10.0
    arm_table_force_threshold: float = 50.0
    arm_cube_force_threshold: float = 20.0
    sustain_steps: int = 3

    def __post_init__(self):
        for name in (
            "finger_force_threshold",
            "hand_table_force_threshold",
            "arm_table_force_threshold",
            "arm_cube_force_threshold",
        ):
            value = float(getattr(self, name))
            if value <= 0.0:
                raise ValueError(f"{name} must be positive")
            object.__setattr__(self, name, value)
        steps = int(self.sustain_steps)
        if steps <= 0:
            raise ValueError("sustain_steps must be positive")
        object.__setattr__(self, "sustain_steps", steps)


@dataclass(frozen=True)
class CubeRandomizationConfig:
    enabled: bool = False
    x_range: tuple = (0.25, 0.25)
    y_range: tuple = (0.0, 0.0)
    yaw_deg_range: tuple = (0.0, 0.0)

    def __post_init__(self):
        enabled = bool(self.enabled)
        object.__setattr__(self, "enabled", enabled)
        for name in ("x_range", "y_range", "yaw_deg_range"):
            values = np.asarray(getattr(self, name), dtype=np.float64).reshape(-1)
            if values.shape != (2,) or not np.all(np.isfinite(values)):
                raise ValueError(f"cube randomization {name} must contain two finite values")
            low, high = float(values[0]), float(values[1])
            if low > high:
                raise ValueError(f"cube randomization {name} lower bound exceeds upper bound")
            if enabled and name == "yaw_deg_range" and low >= high:
                raise ValueError(
                    f"cube randomization {name} must span a positive range"
                )
            object.__setattr__(self, name, (low, high))
        if enabled and self.yaw_deg_range[1] - self.yaw_deg_range[0] > 360.0:
            raise ValueError("cube randomization yaw range cannot exceed 360 degrees")


@dataclass(frozen=True)
class CubeMassRandomizationConfig:
    enabled: bool = False
    mass_range: tuple = (0.05, 0.05)

    def __post_init__(self):
        values = np.asarray(self.mass_range, dtype=np.float64).reshape(-1)
        if values.shape != (2,) or not np.all(np.isfinite(values)):
            raise ValueError("cube mass_range must contain two finite values")
        low, high = float(values[0]), float(values[1])
        if low <= 0.0 or high <= 0.0:
            raise ValueError("cube mass_range values must be positive")
        if low > high:
            raise ValueError("cube mass_range lower bound exceeds upper bound")
        if bool(self.enabled) and low >= high:
            raise ValueError("enabled cube mass_range must span a positive range")
        object.__setattr__(self, "enabled", bool(self.enabled))
        object.__setattr__(self, "mass_range", (low, high))


@dataclass(frozen=True)
class CubeSizeRandomizationConfig:
    enabled: bool = False
    edge_length_range: tuple = (0.05, 0.05)

    def __post_init__(self):
        values = np.asarray(self.edge_length_range, dtype=np.float64).reshape(-1)
        if values.shape != (2,) or not np.all(np.isfinite(values)):
            raise ValueError("cube edge_length_range must contain two finite values")
        low, high = float(values[0]), float(values[1])
        if low <= 0.0 or high <= 0.0:
            raise ValueError("cube edge_length_range values must be positive")
        if low > high:
            raise ValueError("cube edge_length_range lower bound exceeds upper bound")
        if bool(self.enabled) and low >= high:
            raise ValueError("enabled cube edge_length_range must span a positive range")
        object.__setattr__(self, "enabled", bool(self.enabled))
        object.__setattr__(self, "edge_length_range", (low, high))


def sample_cube_masses(
    config: CubeMassRandomizationConfig,
    nominal_mass: float,
    rng: np.random.Generator,
    count: int,
) -> np.ndarray:
    count = int(count)
    if count <= 0:
        raise ValueError("count must be positive")
    nominal = float(nominal_mass)
    if not math.isfinite(nominal) or nominal <= 0.0:
        raise ValueError("nominal_mass must be finite and positive")
    if not config.enabled:
        return np.full(count, nominal, dtype=np.float64)
    return rng.uniform(config.mass_range[0], config.mass_range[1], size=count)


def sample_cube_edge_lengths(
    config: CubeSizeRandomizationConfig,
    nominal_edge_length: float,
    rng: np.random.Generator,
    count: int,
) -> np.ndarray:
    count = int(count)
    if count <= 0:
        raise ValueError("count must be positive")
    nominal = float(nominal_edge_length)
    if not math.isfinite(nominal) or nominal <= 0.0:
        raise ValueError("nominal_edge_length must be finite and positive")
    if not config.enabled:
        return np.full(count, nominal, dtype=np.float64)
    return rng.uniform(
        config.edge_length_range[0], config.edge_length_range[1], size=count
    )


def sample_cube_initial_poses(
    config: CubeRandomizationConfig,
    base_pose,
    rng: np.random.Generator,
    count: int,
) -> np.ndarray:
    count = int(count)
    if count <= 0:
        raise ValueError("count must be positive")
    base = np.asarray(base_pose, dtype=np.float64)
    if base.shape != (7,) or not np.all(np.isfinite(base)):
        raise ValueError("base_pose must be a finite 7-vector [x,y,z,qx,qy,qz,qw]")
    if not config.enabled:
        return np.tile(base, (count, 1))
    poses = np.empty((count, 7), dtype=np.float64)
    poses[:, 0] = rng.uniform(config.x_range[0], config.x_range[1], size=count)
    poses[:, 1] = rng.uniform(config.y_range[0], config.y_range[1], size=count)
    poses[:, 2] = base[2]
    yaws = np.deg2rad(
        rng.uniform(config.yaw_deg_range[0], config.yaw_deg_range[1], size=count)
    )
    poses[:, 3] = 0.0
    poses[:, 4] = 0.0
    poses[:, 5] = np.sin(0.5 * yaws)
    poses[:, 6] = np.cos(0.5 * yaws)
    return poses


@dataclass(frozen=True)
class EnvConfigBundle:
    scene: SceneConfig
    action_space_path: Path
    coupling_config_path: Path
    palm_sensors_path: Path
    reward: RewardConfig
    termination: TerminationConfig
    fingertip_links: tuple
    contact: ContactSettings
    proximity_max_distance: float
    cube_randomization: CubeRandomizationConfig
    cube_mass_randomization: CubeMassRandomizationConfig
    cube_size_randomization: CubeSizeRandomizationConfig
    frozen_action_joints: tuple = ()


def _read_json(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"JSON root must be an object: {path}")
    return data


def _load_reward_config(path: Path) -> RewardConfig:
    if not path.is_file():
        raise FileNotFoundError(f"reward config not found: {path}")
    raw = _read_json(path)
    if "schema_version" in raw and int(raw["schema_version"]) != 1:
        raise ValueError(f"unsupported reward config schema: {raw['schema_version']}")
    values = raw.get("reward", {k: v for k, v in raw.items() if k != "schema_version"})
    if not isinstance(values, dict):
        raise ValueError("reward config must contain an object")
    allowed = {field.name for field in fields(RewardConfig)}
    unknown = sorted(set(values) - allowed)
    if unknown:
        raise ValueError(f"unknown reward config keys: {unknown}")
    kwargs = {field.name: float(values[field.name]) for field in fields(RewardConfig) if field.name in values}
    return RewardConfig(**kwargs)


def load_env_config(env_config_path, reward_config_path=None) -> EnvConfigBundle:
    """Load and validate scene, sensor, contact, termination, and reward settings."""
    env_path = Path(env_config_path).resolve()
    if not env_path.is_file():
        raise FileNotFoundError(f"environment config not found: {env_path}")
    raw = _read_json(env_path)
    if "schema_version" in raw and int(raw["schema_version"]) != 1:
        raise ValueError(f"unsupported environment config schema: {raw['schema_version']}")

    scene = SceneConfig.from_json(env_path)
    if abs(scene.sim_dt - specs.SIM_DT) > 1e-9:
        raise ValueError(f"scene sim_dt must match specs.SIM_DT={specs.SIM_DT}")

    assets = raw.get("assets")
    if not isinstance(assets, dict):
        raise ValueError("environment config must contain an assets object")

    def resolve_asset(key: str) -> Path:
        if key not in assets:
            raise ValueError(f"environment config assets missing {key!r}")
        path = (env_path.parent / assets[key]).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"{key} asset not found: {path}")
        return path

    action_space_path = resolve_asset("action_space")
    coupling_config_path = resolve_asset("joint_coupling")
    palm_sensors_path = resolve_asset("palm_sensors")

    task = raw.get("task", {})
    if not isinstance(task, dict):
        raise ValueError("environment config task section must be an object")
    action_repeat = int(task.get("action_repeat", specs.ACTION_REPEAT))
    if action_repeat != specs.ACTION_REPEAT:
        raise ValueError(f"task.action_repeat must be {specs.ACTION_REPEAT}, got {action_repeat}")
    frozen_raw = task.get("frozen_action_joints", [])
    if not isinstance(frozen_raw, list) or not all(isinstance(name, str) for name in frozen_raw):
        raise ValueError("task.frozen_action_joints must be a list of joint names")
    frozen_action_joints = tuple(frozen_raw)
    specs.resolve_action_joints(frozen_action_joints)
    proximity_max_distance = float(task.get("proximity_max_distance", 0.10))
    if proximity_max_distance <= 0.0:
        raise ValueError("task.proximity_max_distance must be positive")

    fingertip_raw = task.get("fingertip_links", dict(DEFAULT_FINGERTIP_LINKS))
    if not isinstance(fingertip_raw, dict):
        raise ValueError("task.fingertip_links must be an object")
    expected_fingers = {name for name, _ in DEFAULT_FINGERTIP_LINKS}
    if set(fingertip_raw) != expected_fingers:
        raise ValueError(f"task.fingertip_links must define exactly {sorted(expected_fingers)}")
    fingertip_links = tuple((name, str(fingertip_raw[name])) for name, _ in DEFAULT_FINGERTIP_LINKS)
    if len({link for _, link in fingertip_links}) != len(fingertip_links):
        raise ValueError("task.fingertip_links must reference distinct links")

    contact_raw = task.get("contact", {})
    if not isinstance(contact_raw, dict):
        raise ValueError("task.contact must be an object")
    contact = ContactSettings(
        finger_force_threshold=float(contact_raw.get("finger_force_threshold", 0.5)),
        hand_table_force_threshold=float(contact_raw.get("hand_table_force_threshold", 10.0)),
        arm_table_force_threshold=float(contact_raw.get("arm_table_force_threshold", 50.0)),
        arm_cube_force_threshold=float(contact_raw.get("arm_cube_force_threshold", 20.0)),
        sustain_steps=int(contact_raw.get("sustain_steps", 3)),
    )

    termination_raw = task.get("termination", {})
    if not isinstance(termination_raw, dict):
        raise ValueError("task.termination must be an object")
    termination_mode = str(termination_raw.get("mode", "pregrasp")).strip().lower()
    if termination_mode not in ("pregrasp", "grasp"):
        raise ValueError("task.termination.mode must be 'pregrasp' or 'grasp'")
    table_top_z = float(scene.table.center_xyz[2] + 0.5 * scene.table.size_xyz[2])
    termination = TerminationConfig(
        mode=termination_mode,
        max_steps=int(termination_raw.get("max_steps", specs.MAX_EPISODE_STEPS)),
        pregrasp_angle_threshold_deg=float(
            termination_raw.get("pregrasp_angle_threshold_deg", 30.0)
        ),
        pregrasp_distance_threshold=float(
            termination_raw.get("pregrasp_distance_threshold", 0.12)
        ),
        pregrasp_hold_steps=int(termination_raw.get("pregrasp_hold_steps", 15)),
        grasp_lift_height=float(termination_raw.get("grasp_lift_height", 0.04)),
        grasp_stable_steps=int(termination_raw.get("grasp_stable_steps", 15)),
        drop_detect_height=float(
            termination_raw.get("drop_detect_height", 0.08)
        ),
        drop_fail_steps=int(termination_raw.get("drop_fail_steps", 9)),
        initial_cube_z=float(scene.cube.initial_position_xyz[2]),
        table_top_z=table_top_z,
        table_half_x=float(0.5 * scene.table.size_xyz[0]),
        table_half_y=float(0.5 * scene.table.size_xyz[1]),
    )

    reward_path = (
        Path(reward_config_path).resolve()
        if reward_config_path is not None
        else env_path.with_name("reward_stage1.json")
    )
    reward = _load_reward_config(reward_path)

    nominal_cube_edge = float(scene.cube.size_xyz[0])
    cube_rest_clearance = (
        float(scene.cube.initial_position_xyz[2])
        - table_top_z
        - 0.5 * nominal_cube_edge
    )
    if cube_rest_clearance < 0.0:
        raise ValueError("cube initial position intersects the table top")

    size_randomization_raw = task.get("cube_size_randomization", {})
    if not isinstance(size_randomization_raw, dict):
        raise ValueError("task.cube_size_randomization must be an object")
    size_enabled = size_randomization_raw.get("enabled", False)
    if not isinstance(size_enabled, bool):
        raise ValueError("task.cube_size_randomization.enabled must be boolean")
    size_range_raw = size_randomization_raw.get(
        "edge_length_range", (nominal_cube_edge, nominal_cube_edge)
    )
    if not isinstance(size_range_raw, (list, tuple)) or len(size_range_raw) != 2:
        raise ValueError(
            "task.cube_size_randomization.edge_length_range must contain two values"
        )
    cube_size_randomization = CubeSizeRandomizationConfig(
        enabled=size_enabled,
        edge_length_range=(float(size_range_raw[0]), float(size_range_raw[1])),
    )
    if cube_size_randomization.enabled:
        cube_size = np.asarray(scene.cube.size_xyz, dtype=np.float64)
        if not np.allclose(cube_size, cube_size[0], rtol=0.0, atol=1e-9):
            raise ValueError("cube_size_randomization requires an isotropic cube")

    randomization_raw = task.get("cube_initial_randomization", {})
    if not isinstance(randomization_raw, dict):
        raise ValueError("task.cube_initial_randomization must be an object")
    enabled = randomization_raw.get("enabled", False)
    if not isinstance(enabled, bool):
        raise ValueError("task.cube_initial_randomization.enabled must be boolean")

    def parse_range(key, default):
        value = randomization_raw.get(key, default)
        if not isinstance(value, (list, tuple)) or len(value) != 2:
            raise ValueError(
                f"task.cube_initial_randomization.{key} must contain two values"
            )
        return float(value[0]), float(value[1])

    initial_x, initial_y = scene.cube.initial_position_xyz[:2]
    cube_randomization = CubeRandomizationConfig(
        enabled=enabled,
        x_range=parse_range("x_range", (initial_x, initial_x)),
        y_range=parse_range("y_range", (initial_y, initial_y)),
        yaw_deg_range=parse_range("yaw_deg_range", (0.0, 0.0)),
    )
    if cube_randomization.enabled:
        boundary_edge = (
            cube_size_randomization.edge_length_range[1]
            if cube_size_randomization.enabled
            else nominal_cube_edge
        )
        half_x = 0.5 * boundary_edge
        half_y = 0.5 * boundary_edge
        horizontal_radius = math.hypot(half_x, half_y)
        table_min_x = scene.table.center_xyz[0] - 0.5 * scene.table.size_xyz[0]
        table_max_x = scene.table.center_xyz[0] + 0.5 * scene.table.size_xyz[0]
        table_min_y = scene.table.center_xyz[1] - 0.5 * scene.table.size_xyz[1]
        table_max_y = scene.table.center_xyz[1] + 0.5 * scene.table.size_xyz[1]
        if cube_randomization.x_range[0] - horizontal_radius < table_min_x:
            raise ValueError("cube randomization x_range exceeds table bounds")
        if cube_randomization.x_range[1] + horizontal_radius > table_max_x:
            raise ValueError("cube randomization x_range exceeds table bounds")
        if cube_randomization.y_range[0] - horizontal_radius < table_min_y:
            raise ValueError("cube randomization y_range exceeds table bounds")
        if cube_randomization.y_range[1] + horizontal_radius > table_max_y:
            raise ValueError("cube randomization y_range exceeds table bounds")

    mass_randomization_raw = task.get("cube_mass_randomization", {})
    if not isinstance(mass_randomization_raw, dict):
        raise ValueError("task.cube_mass_randomization must be an object")
    mass_enabled = mass_randomization_raw.get("enabled", False)
    if not isinstance(mass_enabled, bool):
        raise ValueError("task.cube_mass_randomization.enabled must be boolean")
    mass_range_raw = mass_randomization_raw.get(
        "mass_range", (scene.cube.mass, scene.cube.mass)
    )
    if not isinstance(mass_range_raw, (list, tuple)) or len(mass_range_raw) != 2:
        raise ValueError(
            "task.cube_mass_randomization.mass_range must contain two values"
        )
    cube_mass_randomization = CubeMassRandomizationConfig(
        enabled=mass_enabled,
        mass_range=(float(mass_range_raw[0]), float(mass_range_raw[1])),
    )

    return EnvConfigBundle(
        scene=scene,
        action_space_path=action_space_path,
        coupling_config_path=coupling_config_path,
        palm_sensors_path=palm_sensors_path,
        reward=reward,
        termination=termination,
        fingertip_links=fingertip_links,
        contact=contact,
        proximity_max_distance=proximity_max_distance,
        cube_randomization=cube_randomization,
        cube_mass_randomization=cube_mass_randomization,
        cube_size_randomization=cube_size_randomization,
        frozen_action_joints=frozen_action_joints,
    )


@dataclass(frozen=True)
class _RawSceneState:
    joint_positions: np.ndarray
    joint_velocities: np.ndarray
    palm_link_positions: np.ndarray
    palm_link_quaternions: np.ndarray
    palm_positions: np.ndarray
    palm_normals: np.ndarray
    fingertip_pad_positions: np.ndarray
    tool0_linear_velocities: np.ndarray
    tool0_angular_velocities: np.ndarray
    cube_half_extents: np.ndarray
    cube_positions: np.ndarray
    cube_quaternions: np.ndarray
    cube_linear_velocities: np.ndarray
    cube_angular_velocities: np.ndarray


class IsaacVecEnv(VecEnv):
    """Vectorized Isaac Gym environment implementing the Stable-Baselines3 VecEnv API."""

    def __init__(
        self,
        env_config_path,
        reward_config_path=None,
        *,
        num_envs=None,
        num_envs_per_row=None,
        use_gpu: bool = True,
        seed=None,
    ):
        if not _HAS_SB3:
            raise ImportError("IsaacVecEnv requires stable-baselines3 and gymnasium")

        bundle = load_env_config(env_config_path, reward_config_path)
        scene_config = bundle.scene
        if num_envs is not None:
            num_envs = int(num_envs)
            if num_envs <= 0:
                raise ValueError("num_envs must be positive")
            if num_envs_per_row is None:
                num_envs_per_row = max(1, int(math.ceil(math.sqrt(num_envs))))
            scene_config = replace(
                scene_config,
                num_envs=num_envs,
                num_envs_per_row=int(num_envs_per_row),
            )
        elif num_envs_per_row is not None:
            scene_config = replace(scene_config, num_envs_per_row=int(num_envs_per_row))
        self.scene_config = scene_config
        self._bundle = replace(bundle, scene=scene_config)
        self._seed = None if seed is None else int(seed)
        self._reset_rng = np.random.default_rng(self._seed)

        self._closed = True
        # Pairwise RigidContact queries require the CPU tensor pipeline; PhysX
        # itself still runs on the GPU when use_gpu=True.
        self.scene = build_scene(scene_config, use_gpu=use_gpu, use_gpu_pipeline=False)
        try:
            if not _ISAACGYM_IMPORTABLE:
                raise ImportError("Isaac Gym is not importable in this Python environment")
            import torch

            self._torch = torch
            self._gymtorch = _isaac_gymtorch
            self._gym = self.scene.gym
            self._gymapi = self.scene.gymapi
            self._sim = self.scene.sim
            self._num_envs = scene_config.num_envs
            self._num_dofs = self.scene.num_dofs

            self._action_mapper = ActionMapper.from_json(
                self._bundle.action_space_path,
                self._bundle.coupling_config_path,
                self.scene.robot_dof_names,
                self.scene.dof_lower,
                self.scene.dof_upper,
                frozen_joints=self._bundle.frozen_action_joints,
            )
            self._action_dim = self._action_mapper.action_dim
            self._action_dof_indices = self._action_mapper.action_dof_indices
            action_lower = self.scene.dof_lower[self._action_dof_indices]
            action_upper = self.scene.dof_upper[self._action_dof_indices]
            action_velocity_limits = self.scene.dof_velocity_limits[self._action_dof_indices]
            missing_closure = [
                name
                for name in specs.FINGER_CLOSURE_JOINTS
                if name not in self._action_mapper.action_joints
            ]
            if missing_closure:
                raise ValueError(
                    f"finger closure joints must remain active: {missing_closure}"
                )
            self._finger_closure_action_indices = np.asarray(
                [self._action_mapper.action_joints.index(name) for name in specs.FINGER_CLOSURE_JOINTS],
                dtype=np.int64,
            )
            if "joint4" not in self._action_mapper.action_joints:
                raise ValueError("index closure joint 'joint4' must remain active")
            self._index_joint_action_index = self._action_mapper.action_joints.index("joint4")
            self._finger_closure_lower = action_lower[self._finger_closure_action_indices]
            self._finger_closure_upper = action_upper[self._finger_closure_action_indices]
            self._observation_builder = ObservationBuilder(
                joint_lower=action_lower,
                joint_upper=action_upper,
                joint_velocity_limits=action_velocity_limits,
                proximity_max_distance=self._bundle.proximity_max_distance,
            )
            self._observation_dim = self._observation_builder.observation_dim
            self._proximity_sensor = PalmProximitySensor.from_json(
                self._bundle.palm_sensors_path,
                max_distance=self._bundle.proximity_max_distance,
            )

            if PALM_BODY_NAME not in self.scene.robot_body_names:
                raise ValueError(f"palm link not found: {PALM_BODY_NAME}")
            # robot_body_indices columns follow robot_body_names (asset order),
            # while robot_local_body_index_by_name contains env-local indices.
            self._palm_body_asset_index = int(
                self.scene.robot_body_names.index(PALM_BODY_NAME)
            )
            self._palm_body_global_indices = self.scene.robot_body_indices[
                :, self._palm_body_asset_index
            ]
            if TOOL0_BODY_NAME not in self.scene.robot_body_names:
                raise ValueError(f"tool0 link not found: {TOOL0_BODY_NAME}")
            tool0_asset_index = int(
                self.scene.robot_body_names.index(TOOL0_BODY_NAME)
            )
            self._tool0_body_global_indices = self.scene.robot_body_indices[
                :, tool0_asset_index
            ]
            fingertip_asset_indices = []
            fingertip_pad_local = []
            for finger_name, link_name in self._bundle.fingertip_links:
                if link_name not in self.scene.robot_body_names:
                    raise ValueError(f"fingertip link not found: {link_name}")
                if finger_name not in DEFAULT_FINGERTIP_PAD_LOCAL:
                    raise ValueError(f"fingertip pad point not found: {finger_name}")
                fingertip_asset_indices.append(
                    self.scene.robot_body_names.index(link_name)
                )
                fingertip_pad_local.append(DEFAULT_FINGERTIP_PAD_LOCAL[finger_name])
            self._fingertip_body_global_indices = self.scene.robot_body_indices[
                :, fingertip_asset_indices
            ]
            self._fingertip_pad_local = np.stack(fingertip_pad_local, axis=0)
            finger_names = [
                name for name, _ in self._bundle.fingertip_links
            ]
            self._thumb_finger_index = finger_names.index("thumb")
            self._index_finger_index = finger_names.index("index")

            finger_body_indices = {}
            for finger_name, link_name in self._bundle.fingertip_links:
                if link_name not in self.scene.robot_local_body_index_by_name:
                    raise ValueError(f"fingertip link not found: {link_name}")
                finger_body_indices[finger_name] = int(
                    self.scene.robot_local_body_index_by_name[link_name]
                )
            hand_body_indices = [
                self.scene.robot_local_body_index_by_name[name]
                for name in self.scene.robot_body_names
                if classify_robot_body(name) == "hand"
            ]
            arm_body_indices = [
                self.scene.robot_local_body_index_by_name[name]
                for name in self.scene.robot_body_names
                if classify_robot_body(name) == "arm"
            ]
            contact_cfg = self._bundle.contact
            self._contact_monitor = ContactMonitor(
                num_envs=self._num_envs,
                finger_body_indices=finger_body_indices,
                hand_body_indices=hand_body_indices,
                arm_body_indices=arm_body_indices,
                cube_body_index=self.scene.cube_local_body_index,
                table_body_index=self.scene.table_local_body_index,
                finger_force_threshold=contact_cfg.finger_force_threshold,
                hand_table_force_threshold=contact_cfg.hand_table_force_threshold,
                arm_table_force_threshold=contact_cfg.arm_table_force_threshold,
                arm_cube_force_threshold=contact_cfg.arm_cube_force_threshold,
                sustain_steps=contact_cfg.sustain_steps,
            )
            self._reward_function = RewardFunction(
                self._bundle.reward,
                self._num_envs,
                self.scene.cube_half_extents,
                action_dim=self._action_dim,
                initial_cube_z=float(self.scene_config.cube.initial_position_xyz[2]),
                thumb_finger_index=self._thumb_finger_index,
                index_finger_index=self._index_finger_index,
            )
            self._termination_manager = TerminationManager(
                self._bundle.termination,
                self._num_envs,
            )

            self._initial_dof_positions = self.scene.initial_dof_positions.astype(np.float32)
            self._initial_dof_targets = self._action_mapper.initialize_targets(
                self.scene_config.initial_q_dict
            ).astype(np.float32)
            self._q_targets = np.tile(
                self._initial_dof_targets.astype(np.float64), (self._num_envs, 1)
            )
            self._previous_actions = np.zeros(
                (self._num_envs, self._action_dim), dtype=np.float32
            )
            self._step_counts = np.zeros(self._num_envs, dtype=np.int64)
            self._actions = None
            self._cube_initial_poses = np.tile(
                self.scene.initial_cube_pose, (self._num_envs, 1)
            )
            self._cube_masses = np.full(
                self._num_envs,
                float(self.scene_config.cube.mass),
                dtype=np.float64,
            )
            self._nominal_cube_edge_length = float(
                self.scene_config.cube.size_xyz[0]
            )
            self._table_top_z = float(
                self.scene_config.table.center_xyz[2]
                + 0.5 * self.scene_config.table.size_xyz[2]
            )
            self._cube_rest_clearance = float(
                self.scene.initial_cube_pose[2]
                - self._table_top_z
                - 0.5 * self._nominal_cube_edge_length
            )
            self._cube_edge_lengths = np.full(
                self._num_envs,
                self._nominal_cube_edge_length,
                dtype=np.float64,
            )

            observation_space = spaces.Box(
                low=-np.inf,
                high=np.inf,
                shape=(self._observation_dim,),
                dtype=np.float32,
            )
            action_space = spaces.Box(
                low=-1.0,
                high=1.0,
                shape=(self._action_dim,),
                dtype=np.float32,
            )
            self.render_mode = None
            super().__init__(self._num_envs, observation_space, action_space)

            self._dof_state_flat = self._gymtorch.wrap_tensor(
                self._gym.acquire_dof_state_tensor(self._sim)
            )
            self._rigid_body_state_flat = self._gymtorch.wrap_tensor(
                self._gym.acquire_rigid_body_state_tensor(self._sim)
            )
            self._root_state_flat = self._gymtorch.wrap_tensor(
                self._gym.acquire_actor_root_state_tensor(self._sim)
            )
            self._refresh_tensors()
            self._closed = False
            self.reset()
        except Exception:
            self.scene.close()
            self._closed = True
            raise

    @property
    def bundle(self) -> EnvConfigBundle:
        return self._bundle

    @property
    def cube_initial_poses(self) -> np.ndarray:
        return self._cube_initial_poses.copy()

    @property
    def cube_masses(self) -> np.ndarray:
        return self._cube_masses.copy()

    @property
    def cube_edge_lengths(self) -> np.ndarray:
        return self._cube_edge_lengths.copy()

    @property
    def action_joints(self) -> tuple:
        return self._action_mapper.action_joints

    @property
    def frozen_joints(self) -> tuple:
        return self._action_mapper.frozen_joints

    def _normalize_indices(self, indices):
        if indices is None:
            return list(range(self.num_envs))
        array = np.asarray(indices, dtype=np.int64).reshape(-1)
        if np.any(array < 0) or np.any(array >= self.num_envs):
            raise IndexError(f"environment indices out of range: {array.tolist()}")
        return [int(index) for index in array]

    def _refresh_tensors(self) -> None:
        self._gym.refresh_dof_state_tensor(self._sim)
        self._gym.refresh_rigid_body_state_tensor(self._sim)
        self._gym.refresh_actor_root_state_tensor(self._sim)

    def _apply_targets(self) -> None:
        target_tensor = self._dof_state_flat.new_tensor(
            self._q_targets, dtype=self._dof_state_flat.dtype
        ).contiguous()
        if not self._gym.set_dof_position_target_tensor(
            self._sim, self._gymtorch.unwrap_tensor(target_tensor)
        ):
            raise RuntimeError("failed to set DOF position targets")

    def _apply_cube_scales(self, indices, edge_lengths) -> None:
        if not self._bundle.cube_size_randomization.enabled:
            return
        for env_index, edge_length in zip(indices, edge_lengths):
            index = int(env_index)
            scale = float(edge_length) / self._nominal_cube_edge_length
            if not self._gym.set_actor_scale(
                self.scene.envs[index],
                self.scene.cube_actors[index],
                scale,
            ):
                raise RuntimeError("failed to set randomized cube scale")

    def _apply_cube_masses(self, indices, masses) -> None:
        for env_index, mass in zip(indices, masses):
            index = int(env_index)
            env_handle = self.scene.envs[index]
            actor_handle = self.scene.cube_actors[index]
            props = self._gym.get_actor_rigid_body_properties(
                env_handle, actor_handle
            )
            if len(props) != 1:
                raise RuntimeError(
                    f"expected one cube rigid body, got {len(props)}"
                )
            props[0].mass = float(mass)
            if not self._gym.set_actor_rigid_body_properties(
                env_handle, actor_handle, props, True
            ):
                raise RuntimeError("failed to set randomized cube mass")

    def _reset_envs(self, env_ids) -> None:
        indices = np.asarray(env_ids, dtype=np.int64).reshape(-1)
        if len(indices) == 0:
            return
        if np.any(indices < 0) or np.any(indices >= self._num_envs):
            raise ValueError("reset env index out of range")

        self._q_targets[indices] = self._initial_dof_targets.astype(np.float64)
        self._previous_actions[indices] = 0.0
        self._step_counts[indices] = 0

        device = self._dof_state_flat.device
        id_tensor = self._torch.as_tensor(indices, dtype=self._torch.long, device=device)
        dof_view = self._dof_state_flat.view(self._num_envs, self._num_dofs, 2)
        dof_view[id_tensor, :, 0] = self._dof_state_flat.new_tensor(self._initial_dof_positions)
        dof_view[id_tensor, :, 1] = 0.0
        if not self._gym.set_dof_state_tensor(
            self._sim, self._gymtorch.unwrap_tensor(self._dof_state_flat)
        ):
            raise RuntimeError("failed to reset DOF states")

        self._apply_targets()

        root_view = self._root_state_flat.view(-1, 13)
        cube_rows = self._torch.as_tensor(
            self.scene.cube_actor_indices[indices], dtype=self._torch.long, device=device
        )
        cube_poses = sample_cube_initial_poses(
            self._bundle.cube_randomization,
            self.scene.initial_cube_pose,
            self._reset_rng,
            len(indices),
        )
        edge_lengths = sample_cube_edge_lengths(
            self._bundle.cube_size_randomization,
            self._nominal_cube_edge_length,
            self._reset_rng,
            len(indices),
        )
        cube_poses[:, 2] = (
            self._table_top_z
            + 0.5 * edge_lengths
            + self._cube_rest_clearance
        )
        self._cube_initial_poses[indices] = cube_poses
        self._cube_edge_lengths[indices] = edge_lengths
        self._apply_cube_scales(indices, edge_lengths)
        root_view[cube_rows, :7] = self._root_state_flat.new_tensor(cube_poses)
        root_view[cube_rows, 7:13] = 0.0
        if not self._gym.set_actor_root_state_tensor(
            self._sim, self._gymtorch.unwrap_tensor(self._root_state_flat)
        ):
            raise RuntimeError("failed to reset cube root states")
        self._gym.refresh_actor_root_state_tensor(self._sim)
        self._gym.refresh_rigid_body_state_tensor(self._sim)

        cube_masses = sample_cube_masses(
            self._bundle.cube_mass_randomization,
            self.scene_config.cube.mass,
            self._reset_rng,
            len(indices),
        )
        self._cube_masses[indices] = cube_masses
        self._apply_cube_masses(indices, cube_masses)
        self._gym.refresh_rigid_body_state_tensor(self._sim)

        self._contact_monitor.reset(indices)
        self._reward_function.reset(indices)
        self._termination_manager.reset(indices)

    def _gather_raw_state(self) -> _RawSceneState:
        dof_np = self._dof_state_flat.detach().cpu().numpy().reshape(
            self._num_envs, self._num_dofs, 2
        )
        joint_positions = dof_np[:, self._action_dof_indices, 0].astype(np.float64)
        joint_velocities = dof_np[:, self._action_dof_indices, 1].astype(np.float64)

        rigid_np = self._rigid_body_state_flat.detach().cpu().numpy().reshape(-1, 13)
        palm_states = rigid_np[self._palm_body_global_indices]
        palm_link_positions = palm_states[:, 0:3].astype(np.float64)
        palm_link_quaternions = palm_states[:, 3:7].astype(np.float64)
        palm_rotations = np.stack(
            [quat_xyzw_to_matrix(quat) for quat in palm_link_quaternions]
        )
        palm_positions = palm_link_positions + np.einsum(
            "nij,j->ni", palm_rotations, PALM_REFERENCE_LOCAL
        )
        palm_normals = np.einsum("nij,j->ni", palm_rotations, PALM_NORMAL_LOCAL)

        fingertip_pad_positions = np.empty(
            (self._num_envs, self._fingertip_pad_local.shape[0], 3),
            dtype=np.float64,
        )
        for finger_index in range(self._fingertip_pad_local.shape[0]):
            fingertip_states = rigid_np[
                self._fingertip_body_global_indices[:, finger_index]
            ]
            fingertip_positions = fingertip_states[:, 0:3].astype(np.float64)
            fingertip_quats = fingertip_states[:, 3:7].astype(np.float64)
            fingertip_rotations = np.stack(
                [quat_xyzw_to_matrix(quat) for quat in fingertip_quats]
            )
            fingertip_pad_positions[:, finger_index, :] = (
                fingertip_positions
                + np.einsum(
                    "nij,j->ni",
                    fingertip_rotations,
                    self._fingertip_pad_local[finger_index],
                )
            )

        tool0_states = rigid_np[self._tool0_body_global_indices]
        root_np = self._root_state_flat.detach().cpu().numpy().reshape(-1, 13)
        cube_states = root_np[self.scene.cube_actor_indices].astype(np.float64)
        cube_half_extents = np.repeat(
            (0.5 * self._cube_edge_lengths)[:, None], 3, axis=1
        )
        return _RawSceneState(
            joint_positions=joint_positions,
            joint_velocities=joint_velocities,
            palm_link_positions=palm_link_positions,
            palm_link_quaternions=palm_link_quaternions,
            palm_positions=palm_positions,
            palm_normals=palm_normals,
            fingertip_pad_positions=fingertip_pad_positions,
            tool0_linear_velocities=tool0_states[:, 7:10].astype(np.float64),
            tool0_angular_velocities=tool0_states[:, 10:13].astype(np.float64),
            cube_half_extents=cube_half_extents,
            cube_positions=cube_states[:, 0:3],
            cube_quaternions=cube_states[:, 3:7],
            cube_linear_velocities=cube_states[:, 7:10],
            cube_angular_velocities=cube_states[:, 10:13],
        )

    def _gather_contact_report(self):
        env_indices = []
        body_a = []
        body_b = []
        forces = []
        for env_index, env_handle in enumerate(self.scene.envs):
            contacts = self._gym.get_env_rigid_contacts(env_handle)
            if contacts is None or len(contacts) == 0:
                continue
            magnitudes = np.abs(np.asarray(contacts["lambda"], dtype=np.float64))
            mask = magnitudes > 1e-8
            if not np.any(mask):
                continue
            env_indices.append(np.full(int(mask.sum()), env_index, dtype=np.int64))
            body_a.append(np.asarray(contacts["body0"][mask], dtype=np.int64))
            body_b.append(np.asarray(contacts["body1"][mask], dtype=np.int64))
            forces.append(magnitudes[mask])
        if env_indices:
            env_indices = np.concatenate(env_indices)
            body_a = np.concatenate(body_a)
            body_b = np.concatenate(body_b)
            forces = np.concatenate(forces)
        else:
            env_indices = np.empty(0, dtype=np.int64)
            body_a = np.empty(0, dtype=np.int64)
            body_b = np.empty(0, dtype=np.int64)
            forces = np.empty(0, dtype=np.float64)
        return self._contact_monitor.update(env_indices, body_a, body_b, forces)

    def _compute_observations(self, raw_state: _RawSceneState | None = None) -> np.ndarray:
        if raw_state is None:
            raw_state = self._gather_raw_state()
        proximity = self._proximity_sensor.measure_batch(
            raw_state.palm_link_positions,
            raw_state.palm_link_quaternions,
            raw_state.cube_positions,
            raw_state.cube_quaternions,
            raw_state.cube_half_extents,
        )
        observations = np.empty(
            (self._num_envs, self._observation_dim), dtype=np.float32
        )
        for env_index in range(self._num_envs):
            inputs = ObservationInputs(
                joint_positions=raw_state.joint_positions[env_index],
                joint_velocities=raw_state.joint_velocities[env_index],
                palm_position_world=raw_state.palm_positions[env_index],
                palm_quaternion_xyzw=raw_state.palm_link_quaternions[env_index],
                cube_position_world=raw_state.cube_positions[env_index],
                cube_quaternion_xyzw=raw_state.cube_quaternions[env_index],
                cube_linear_velocity=raw_state.cube_linear_velocities[env_index],
                cube_angular_velocity=raw_state.cube_angular_velocities[env_index],
                previous_action=self._previous_actions[env_index],
                palm_proximity_distances=proximity[env_index],
            )
            observations[env_index] = self._observation_builder.build(inputs)
        return observations

    def reset(self):
        if self._closed:
            raise RuntimeError("environment is closed")
        self._actions = None
        self._reset_envs(np.arange(self._num_envs, dtype=np.int64))
        return self._compute_observations()

    def step_async(self, actions) -> None:
        if self._closed:
            raise RuntimeError("environment is closed")
        array = np.asarray(actions, dtype=np.float32)
        if array.shape != (self._num_envs, self._action_dim):
            raise ValueError(
                f"expected actions shape {(self._num_envs, self._action_dim)}, got {array.shape}"
            )
        if not np.all(np.isfinite(array)):
            raise ValueError("actions contain non-finite values")
        self._actions = array.copy()

    def step_wait(self):
        if self._closed:
            raise RuntimeError("environment is closed")
        if self._actions is None:
            raise RuntimeError("step_async must be called before step_wait")
        actions = np.clip(self._actions, -1.0, 1.0).astype(np.float32)
        self._actions = None

        self._q_targets = self._action_mapper.update(
            self._q_targets, actions
        ).astype(np.float64)
        self._apply_targets()
        for _ in range(specs.ACTION_REPEAT):
            self._gym.simulate(self._sim)
            self._gym.fetch_results(self._sim, True)
        self._refresh_tensors()

        self._step_counts += 1
        raw_state = self._gather_raw_state()
        closure_q = raw_state.joint_positions[:, self._finger_closure_action_indices]
        closure_norm = (closure_q - self._finger_closure_lower) / (
            self._finger_closure_upper - self._finger_closure_lower
        )
        finger_closure = np.clip(closure_norm, 0.0, 1.0).mean(axis=1).astype(np.float64)
        contact_report = self._gather_contact_report()
        pregrasp_distances, pregrasp_alignments = palm_box_alignment_and_distance(
            raw_state.palm_positions,
            raw_state.palm_normals,
            raw_state.cube_positions,
            raw_state.cube_quaternions,
            raw_state.cube_half_extents,
        )
        termination_report = self._termination_manager.update(
            self._step_counts,
            raw_state.cube_positions,
            contact_report.severe_collision,
            pregrasp_distances,
            pregrasp_alignments,
            grasp_valid=contact_report.grasp_valid,
            finger_contact_counts=contact_report.valid_finger_count,
            initial_cube_z=self._cube_initial_poses[:, 2],
        )
        reward_report = self._reward_function.update(
            RewardInputs(
                palm_position_world=raw_state.palm_positions,
                palm_normal_world=raw_state.palm_normals,
                cube_position_world=raw_state.cube_positions,
                cube_quaternion_xyzw=raw_state.cube_quaternions,
                cube_linear_velocity=raw_state.cube_linear_velocities,
                cube_angular_velocity=raw_state.cube_angular_velocities,
                tool0_linear_velocity=raw_state.tool0_linear_velocities,
                tool0_angular_velocity=raw_state.tool0_angular_velocities,
                action=actions,
                previous_action=self._previous_actions,
                finger_closure=finger_closure,
                finger_contacts=contact_report.finger_contacts,
                grasp_valid=contact_report.grasp_valid,
                fingertip_pad_positions=raw_state.fingertip_pad_positions,
                cube_half_extents=raw_state.cube_half_extents,
                initial_cube_z=self._cube_initial_poses[:, 2],
                drop_failed=termination_report.drop_failed,
                stable=termination_report.stable,
                success=termination_report.success,
            ),
            contact_report.severe_collision,
        )
        self._previous_actions = actions.copy()
        observations = self._compute_observations(raw_state)

        terminal_indices = np.flatnonzero(termination_report.dones)
        infos = []
        for env_index in range(self._num_envs):
            initial_pose = self._cube_initial_poses[env_index]
            yaw_rad = 2.0 * math.atan2(
                float(initial_pose[5]), float(initial_pose[6])
            )
            if yaw_rad < 0.0:
                yaw_rad += 2.0 * math.pi
            info = {
                "step": int(self._step_counts[env_index]),
                "reason": str(termination_report.reasons[env_index]),
                "success": bool(termination_report.success[env_index]),
                "failed": bool(termination_report.failed[env_index]),
                "timeout": bool(termination_report.timeout[env_index]),
                "severe_collision": bool(termination_report.severe_collision[env_index]),
                "drop_failed": bool(termination_report.drop_failed[env_index]),
                "pregrasp_reached": bool(termination_report.pregrasp_reached[env_index]),
                "pregrasp_hold_steps": int(
                    termination_report.pregrasp_hold_steps[env_index]
                ),
                "pregrasp_angle_deg": float(
                    termination_report.pregrasp_angle_deg[env_index]
                ),
                "pregrasp_distance": float(
                    termination_report.pregrasp_distance[env_index]
                ),
                "stable": bool(termination_report.stable[env_index]),
                "grasp_hold_steps": int(
                    termination_report.grasp_hold_steps[env_index]
                ),
                "cube_lift": float(
                    raw_state.cube_positions[env_index, 2] - initial_pose[2]
                ),
                "grasp_valid": bool(contact_report.grasp_valid[env_index]),
                "valid_finger_count": int(contact_report.valid_finger_count[env_index]),
                "index_contact": bool(
                    contact_report.finger_contacts[env_index, self._index_finger_index]
                ),
                "finger_contacts": [
                    bool(value) for value in contact_report.finger_contacts[env_index]
                ],
                "index_joint": float(
                    raw_state.joint_positions[env_index, self._index_joint_action_index]
                ),
                "cube_height": float(raw_state.cube_positions[env_index, 2]),
                "cube_mass": float(self._cube_masses[env_index]),
                "cube_edge_length": float(self._cube_edge_lengths[env_index]),
                "cube_initial_z": float(initial_pose[2]),
                "cube_initial_x": float(initial_pose[0]),
                "cube_initial_y": float(initial_pose[1]),
                "cube_initial_yaw_deg": float(math.degrees(yaw_rad)),
                "finger_closure": float(finger_closure[env_index]),
                "TimeLimit.truncated": bool(termination_report.truncated[env_index]),
                "reward_terms": {
                    name: float(values[env_index])
                    for name, values in reward_report.terms.items()
                },
            }
            if termination_report.dones[env_index]:
                info["terminal_observation"] = observations[env_index].copy()
            infos.append(info)

        if len(terminal_indices) > 0:
            self._reset_envs(terminal_indices)
            reset_observations = self._compute_observations()
            observations[terminal_indices] = reset_observations[terminal_indices]

        return (
            observations.astype(np.float32, copy=False),
            reward_report.rewards.astype(np.float32, copy=True),
            termination_report.dones.astype(bool, copy=True),
            infos,
        )

    def close(self) -> None:
        if self._closed:
            return
        self.scene.close()
        self._closed = True

    def get_attr(self, attr_name: str, indices=None):
        if not hasattr(self, attr_name):
            raise AttributeError(attr_name)
        value = getattr(self, attr_name)
        return [value for _ in self._normalize_indices(indices)]

    def set_attr(self, attr_name: str, value, indices=None) -> None:
        setattr(self, attr_name, value)

    def env_method(self, method_name: str, *method_args, indices=None, **method_kwargs):
        raise NotImplementedError(
            "IsaacVecEnv does not expose independent per-environment Python objects"
        )

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [isinstance(self, wrapper_class) for _ in self._normalize_indices(indices)]