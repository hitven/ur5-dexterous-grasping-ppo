"""Stable, versioned contracts shared by environment, training, and evaluation."""

from __future__ import annotations

from collections.abc import Iterable

UR5_WRIST_JOINTS = (
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
)

WRIST_MODULE_JOINTS = (
    "joint17",
    "joint18",
    "joint19",
)

FULL_ACTION_JOINTS = (
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
    "joint17",
    "joint18",
    "joint19",
    "joint4",
    "joint3",
    "joint14",
    "joint13",
)
FULL_ACTION_DIM = len(FULL_ACTION_JOINTS)

# Default stage-0 contract: the lab wrist module is locked and the UR5 wrist
# provides all three rotational DOFs. Override task.frozen_action_joints in the
# environment config (for example, []) to switch action layouts.
DEFAULT_FROZEN_JOINTS = WRIST_MODULE_JOINTS


def resolve_action_joints(frozen_joints: Iterable[str] = ()) -> tuple:
    """Return the active action-joint order after removing frozen joints."""
    frozen = tuple(str(name) for name in frozen_joints)
    if len(set(frozen)) != len(frozen):
        raise ValueError("frozen_joints must be unique")
    unknown = sorted(set(frozen) - set(FULL_ACTION_JOINTS))
    if unknown:
        raise ValueError(f"unknown frozen action joints: {unknown}")
    frozen_set = set(frozen)
    return tuple(name for name in FULL_ACTION_JOINTS if name not in frozen_set)


def observation_layout(action_dim: int) -> tuple:
    """Return observation groups, offsets, and total dimension for an action size."""
    action_dim = int(action_dim)
    if action_dim <= 0:
        raise ValueError("action_dim must be positive")
    groups = (
        ("joint_positions", action_dim),
        ("joint_velocities", action_dim),
        ("hand_object_relative_pose", 7),
        ("cube_world_pose", 7),
        ("cube_twist", 6),
        ("previous_action", action_dim),
        ("palm_proximity", 24),
        ("vision_latent", 64),
    )
    offsets = {}
    offset = 0
    for name, dim in groups:
        offsets[name] = offset
        offset += dim
    return groups, offsets, offset


ACTION_JOINTS = resolve_action_joints(DEFAULT_FROZEN_JOINTS)
ACTION_DIM = len(ACTION_JOINTS)

# Active flexion joints used for the optional near-object closure guidance reward.
# joint13 is thumb abduction (side swing), not flexion closure.
FINGER_CLOSURE_JOINTS = ("joint4", "joint3", "joint14")

OBSERVATION_GROUPS, OBSERVATION_OFFSETS, OBSERVATION_DIM = observation_layout(ACTION_DIM)

SIM_DT = 1.0 / 60.0
ACTION_REPEAT = 2  # 每个动作重复两次，仿真60hz，策略控制30hz
CONTROL_DT = SIM_DT * ACTION_REPEAT
MAX_EPISODE_STEPS = 240  # 最大时间步长，每个episode的长度，1/30*240=8s

PASSIVE_JOINT_MASTERS = (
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
)

OBSERVATION_SCHEMA_VERSION = "obs_v1"