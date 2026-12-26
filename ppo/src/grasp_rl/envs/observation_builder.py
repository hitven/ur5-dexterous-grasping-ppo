"""Build the fixed policy observation for the active action layout."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from grasp_rl import specs
from grasp_rl.normalization import (
    normalize_joint_positions,
    normalize_joint_velocities,
    normalize_proximity_distances,
)
from grasp_rl.quaternion import (
    canonical_quaternion,
    normalize_quaternion,
    quat_xyzw_to_matrix,
    relative_quaternion,
)


@dataclass(frozen=True)
class ObservationInputs:
    joint_positions: np.ndarray
    joint_velocities: np.ndarray
    palm_position_world: np.ndarray
    palm_quaternion_xyzw: np.ndarray
    cube_position_world: np.ndarray
    cube_quaternion_xyzw: np.ndarray
    cube_linear_velocity: np.ndarray
    cube_angular_velocity: np.ndarray
    previous_action: np.ndarray
    palm_proximity_distances: np.ndarray
    vision_latent: np.ndarray | None = None


class ObservationBuilder:
    """Assemble and normalize the observation contract described in plan.md."""

    def __init__(self, joint_lower, joint_upper, joint_velocity_limits, proximity_max_distance: float = 0.10):
        self.joint_lower = np.asarray(joint_lower, dtype=np.float64)
        self.joint_upper = np.asarray(joint_upper, dtype=np.float64)
        self.joint_velocity_limits = np.asarray(joint_velocity_limits, dtype=np.float64)
        if self.joint_lower.ndim != 1 or self.joint_lower.size == 0:
            raise ValueError("joint_lower must be a non-empty 1D array")
        self.action_dim = int(self.joint_lower.size)
        if self.joint_upper.shape != (self.action_dim,) or self.joint_velocity_limits.shape != (self.action_dim,):
            raise ValueError("joint limit and velocity arrays must match ACTION_DIM")
        if np.any(self.joint_upper <= self.joint_lower):
            raise ValueError("upper joint limits must exceed lower limits")
        if np.any(self.joint_velocity_limits <= 0.0):
            raise ValueError("joint velocity limits must be positive")
        self.proximity_max_distance = float(proximity_max_distance)
        if self.proximity_max_distance <= 0.0:
            raise ValueError("proximity_max_distance must be positive")
        self.observation_groups, self.observation_offsets, self.observation_dim = specs.observation_layout(
            self.action_dim
        )
        self._dims = dict(self.observation_groups)

    @staticmethod
    def _vector(value, size: int, name: str) -> np.ndarray:
        array = np.asarray(value, dtype=np.float64)
        if array.shape != (size,):
            raise ValueError(f"{name} must have shape ({size},), got {array.shape}")
        if not np.all(np.isfinite(array)):
            raise ValueError(f"{name} contains non-finite values")
        return array

    def build(self, state: ObservationInputs) -> np.ndarray:
        q = self._vector(state.joint_positions, self.action_dim, "joint_positions")
        qdot = self._vector(state.joint_velocities, self.action_dim, "joint_velocities")
        palm_pos = self._vector(state.palm_position_world, 3, "palm_position_world")
        palm_quat = normalize_quaternion(self._vector(state.palm_quaternion_xyzw, 4, "palm_quaternion_xyzw"))
        cube_pos = self._vector(state.cube_position_world, 3, "cube_position_world")
        cube_quat = canonical_quaternion(
            self._vector(state.cube_quaternion_xyzw, 4, "cube_quaternion_xyzw")
        )
        cube_lin_vel = self._vector(state.cube_linear_velocity, 3, "cube_linear_velocity")
        cube_ang_vel = self._vector(state.cube_angular_velocity, 3, "cube_angular_velocity")
        previous_action = self._vector(state.previous_action, self.action_dim, "previous_action")
        proximity = self._vector(
            state.palm_proximity_distances, self._dims["palm_proximity"], "palm_proximity_distances"
        )
        vision_dim = self._dims["vision_latent"]
        if state.vision_latent is None:
            vision = np.zeros(vision_dim, dtype=np.float32)
        else:
            vision = self._vector(state.vision_latent, vision_dim, "vision_latent").astype(np.float32)

        q_norm = normalize_joint_positions(q, self.joint_lower, self.joint_upper)
        qdot_norm = normalize_joint_velocities(qdot, self.joint_velocity_limits)
        proximity_norm = normalize_proximity_distances(proximity, self.proximity_max_distance)

        cube_rotation = quat_xyzw_to_matrix(cube_quat)
        relative_position = cube_rotation.T @ (palm_pos - cube_pos)
        relative_orientation = canonical_quaternion(relative_quaternion(cube_quat, palm_quat))
        relative_pose = np.concatenate([relative_position, relative_orientation]).astype(np.float32)
        cube_pose = np.concatenate([cube_pos, cube_quat]).astype(np.float32)
        cube_twist = np.concatenate([cube_lin_vel, cube_ang_vel]).astype(np.float32)

        groups = {
            "joint_positions": q_norm,
            "joint_velocities": qdot_norm,
            "hand_object_relative_pose": relative_pose,
            "cube_world_pose": cube_pose,
            "cube_twist": cube_twist,
            "previous_action": np.clip(previous_action, -1.0, 1.0).astype(np.float32),
            "palm_proximity": proximity_norm,
            "vision_latent": vision,
        }
        observation = np.concatenate(
            [groups[name] for name, _ in self.observation_groups]
        ).astype(np.float32)
        if observation.shape != (self.observation_dim,):
            raise RuntimeError(f"observation shape mismatch: {observation.shape}")
        return observation