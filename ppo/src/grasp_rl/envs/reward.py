"""Configurable pregrasp and grasp rewards."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from grasp_rl import specs
from grasp_rl.geometry import (
    palm_box_alignment_and_distance,
    point_to_box_surface_distance,
)
from grasp_rl.quaternion import quat_xyzw_to_matrix


@dataclass(frozen=True)
class RewardConfig:
    approach_weight: float = 4.0
    approach_max_distance: float = 0.40
    approach_min_distance: float = 0.01
    smooth_weight: float = 0.01
    collision_penalty: float = 2.0

    # Stage-1 grasp terms. Zero weights keep the stage-0 reward unchanged.
    finger_closure_weight: float = 0.0
    closure_max_angle_deg: float = 30.0
    closure_max_distance: float = 0.12
    closure_target: float = 0.5
    fingertip_distance_weight: float = 0.0
    index_fingertip_distance_weight: float = 0.0
    fingertip_max_distance: float = 0.12
    fingertip_min_distance: float = 0.005
    contact_weight: float = 0.0
    index_contact_bonus: float = 0.0
    index_success_bonus: float = 0.0
    index_contact_duration_weight: float = 0.0
    index_contact_duration_steps: float = 15.0
    grasp_weight: float = 0.0
    grasp_decay: float = 0.9
    grasp_table_fraction: float = 0.2
    grasp_lift_threshold: float = 0.01
    lift_weight: float = 0.0
    lift_height: float = 0.08
    lift_milestone_bonus: float = 0.0
    linear_velocity_penalty_weight: float = 0.0
    angular_velocity_penalty_weight: float = 0.0
    linear_velocity_scale: float = 1.0
    angular_velocity_scale: float = 20.0
    tool0_linear_velocity_penalty_weight: float = 0.0
    tool0_angular_velocity_penalty_weight: float = 0.0
    tool0_linear_velocity_scale: float = 0.8
    tool0_angular_velocity_scale: float = 6.0
    hold_weight: float = 0.0
    success_bonus: float = 0.0
    overlift_penalty_weight: float = 0.0
    overlift_height: float = 0.10
    overlift_span: float = 0.10
    drop_penalty_weight: float = 0.0


@dataclass(frozen=True)
class RewardInputs:
    palm_position_world: np.ndarray
    palm_normal_world: np.ndarray
    cube_position_world: np.ndarray
    cube_quaternion_xyzw: np.ndarray
    action: np.ndarray
    previous_action: np.ndarray
    cube_linear_velocity: np.ndarray | None = None
    cube_angular_velocity: np.ndarray | None = None
    tool0_linear_velocity: np.ndarray | None = None
    tool0_angular_velocity: np.ndarray | None = None
    finger_closure: np.ndarray | None = None
    finger_contacts: np.ndarray | None = None
    grasp_valid: np.ndarray | None = None
    fingertip_pad_positions: np.ndarray | None = None
    cube_half_extents: np.ndarray | None = None
    initial_cube_z: np.ndarray | None = None
    drop_failed: np.ndarray | None = None
    stable: np.ndarray | None = None
    success: np.ndarray | None = None


@dataclass(frozen=True)
class RewardReport:
    rewards: np.ndarray
    terms: dict


class RewardFunction:
    """Compute configured approach, grasp, lift, and safety reward terms."""

    def __init__(
        self,
        config: RewardConfig,
        num_envs: int,
        cube_half_extents,
        action_dim=None,
        initial_cube_z: float = 0.827,
        thumb_finger_index: int = 4,
        index_finger_index: int = 3,
    ):
        if num_envs <= 0:
            raise ValueError("num_envs must be positive")
        weights = (
            config.approach_weight,
            config.smooth_weight,
            config.collision_penalty,
            config.finger_closure_weight,
            config.fingertip_distance_weight,
            config.index_fingertip_distance_weight,
            config.contact_weight,
            config.index_contact_bonus,
            config.index_success_bonus,
            config.index_contact_duration_weight,
            config.grasp_weight,
            config.lift_weight,
            config.lift_milestone_bonus,
            config.linear_velocity_penalty_weight,
            config.angular_velocity_penalty_weight,
            config.tool0_linear_velocity_penalty_weight,
            config.tool0_angular_velocity_penalty_weight,
            config.hold_weight,
            config.success_bonus,
            config.overlift_penalty_weight,
            config.drop_penalty_weight,
        )
        if any(value < 0.0 for value in weights):
            raise ValueError("reward weights/penalties must be non-negative")
        if config.approach_max_distance <= 0.0:
            raise ValueError("approach_max_distance must be positive")
        if not (0.0 <= config.approach_min_distance < config.approach_max_distance):
            raise ValueError(
                "approach_min_distance must be in [0, approach_max_distance)"
            )
        if not (0.0 < config.closure_max_angle_deg <= 180.0):
            raise ValueError("closure_max_angle_deg must be in (0, 180]")
        if config.closure_max_distance <= 0.0:
            raise ValueError("closure_max_distance must be positive")
        if config.closure_target <= 0.0:
            raise ValueError("closure_target must be positive")
        if config.fingertip_max_distance <= 0.0:
            raise ValueError("fingertip_max_distance must be positive")
        if not (0.0 <= config.fingertip_min_distance < config.fingertip_max_distance):
            raise ValueError("fingertip_min_distance must be in [0, fingertip_max_distance)")
        if not (0.0 < config.grasp_decay < 1.0):
            raise ValueError("grasp_decay must be in (0, 1)")
        if not (0.0 <= config.grasp_table_fraction <= 1.0):
            raise ValueError("grasp_table_fraction must be in [0, 1]")
        if config.grasp_lift_threshold < 0.0:
            raise ValueError("grasp_lift_threshold must be non-negative")
        if config.lift_height <= 0.0:
            raise ValueError("lift_height must be positive")
        if config.linear_velocity_scale <= 0.0:
            raise ValueError("linear_velocity_scale must be positive")
        if config.angular_velocity_scale <= 0.0:
            raise ValueError("angular_velocity_scale must be positive")
        if config.tool0_linear_velocity_scale <= 0.0:
            raise ValueError("tool0_linear_velocity_scale must be positive")
        if config.tool0_angular_velocity_scale <= 0.0:
            raise ValueError("tool0_angular_velocity_scale must be positive")
        if config.overlift_height < 0.0:
            raise ValueError("overlift_height must be non-negative")
        if config.overlift_span <= 0.0:
            raise ValueError("overlift_span must be positive")
        if not np.isfinite(config.index_contact_duration_steps):
            raise ValueError("index_contact_duration_steps must be finite")
        duration_steps = int(config.index_contact_duration_steps)
        if (
            duration_steps <= 0
            or duration_steps != config.index_contact_duration_steps
        ):
            raise ValueError(
                "index_contact_duration_steps must be a positive integer"
            )
        half = np.asarray(cube_half_extents, dtype=np.float64)
        if half.shape != (3,) or np.any(half < 0.0):
            raise ValueError("cube_half_extents must have shape (3,) and be non-negative")
        if not np.isfinite(initial_cube_z):
            raise ValueError("initial_cube_z must be finite")

        self.config = config
        self.num_envs = int(num_envs)
        self.action_dim = int(specs.ACTION_DIM if action_dim is None else action_dim)
        if self.action_dim <= 0:
            raise ValueError("action_dim must be positive")
        self.cube_half_extents = half
        self.initial_cube_z = float(initial_cube_z)
        self.thumb_finger_index = int(thumb_finger_index)
        self.index_finger_index = int(index_finger_index)
        self._index_contact_duration_steps = duration_steps
        if self.thumb_finger_index == self.index_finger_index:
            raise ValueError("thumb_finger_index and index_finger_index must differ")

        self._previous_potential = np.full(self.num_envs, np.nan, dtype=np.float64)
        self._previous_closure = np.full(self.num_envs, np.nan, dtype=np.float64)
        self._previous_in_closure_gate = np.zeros(self.num_envs, dtype=bool)
        self._previous_fingertip_potential = np.full(self.num_envs, np.nan, dtype=np.float64)
        self._previous_in_fingertip_gate = np.zeros(self.num_envs, dtype=bool)
        self._previous_index_fingertip_potential = np.full(
            self.num_envs, np.nan, dtype=np.float64
        )
        self._previous_in_index_fingertip_gate = np.zeros(self.num_envs, dtype=bool)
        self._contacted_fingers = None
        self._previous_lift_potential = np.zeros(self.num_envs, dtype=np.float64)
        self._success_awarded = np.zeros(self.num_envs, dtype=bool)
        self._grasp_valid_steps = np.zeros(self.num_envs, dtype=np.int64)
        self._grasp_lift_valid_steps = np.zeros(self.num_envs, dtype=np.int64)
        self._lift_milestone_awarded = np.zeros(self.num_envs, dtype=bool)
        self._index_contact_awarded = np.zeros(self.num_envs, dtype=bool)
        self._index_success_awarded = np.zeros(self.num_envs, dtype=bool)
        self._index_contact_streak = np.zeros(self.num_envs, dtype=np.int64)
        self._index_contact_rewarded_steps = np.zeros(
            self.num_envs, dtype=np.int64
        )

    def reset(self, env_ids=None) -> None:
        if env_ids is None:
            self._previous_potential[:] = np.nan
            self._previous_closure[:] = np.nan
            self._previous_in_closure_gate[:] = False
            self._previous_fingertip_potential[:] = np.nan
            self._previous_in_fingertip_gate[:] = False
            self._previous_index_fingertip_potential[:] = np.nan
            self._previous_in_index_fingertip_gate[:] = False
            if self._contacted_fingers is not None:
                self._contacted_fingers[:] = False
            self._previous_lift_potential[:] = 0.0
            self._success_awarded[:] = False
            self._grasp_valid_steps[:] = 0
            self._grasp_lift_valid_steps[:] = 0
            self._lift_milestone_awarded[:] = False
            self._index_contact_awarded[:] = False
            self._index_success_awarded[:] = False
            self._index_contact_streak[:] = 0
            self._index_contact_rewarded_steps[:] = 0
            return
        indices = np.asarray(env_ids, dtype=np.int64)
        if indices.ndim != 1 or np.any(indices < 0) or np.any(indices >= self.num_envs):
            raise ValueError("env_ids must be a 1D array of valid environment indices")
        self._previous_potential[indices] = np.nan
        self._previous_closure[indices] = np.nan
        self._previous_in_closure_gate[indices] = False
        self._previous_fingertip_potential[indices] = np.nan
        self._previous_in_fingertip_gate[indices] = False
        self._previous_index_fingertip_potential[indices] = np.nan
        self._previous_in_index_fingertip_gate[indices] = False
        if self._contacted_fingers is not None:
            self._contacted_fingers[indices] = False
        self._previous_lift_potential[indices] = 0.0
        self._success_awarded[indices] = False
        self._grasp_valid_steps[indices] = 0
        self._grasp_lift_valid_steps[indices] = 0
        self._lift_milestone_awarded[indices] = False
        self._index_contact_awarded[indices] = False
        self._index_success_awarded[indices] = False
        self._index_contact_streak[indices] = 0
        self._index_contact_rewarded_steps[indices] = 0

    def _batch(self, value, width: int, name: str) -> np.ndarray:
        array = np.asarray(value, dtype=np.float64)
        if array.shape != (self.num_envs, width):
            raise ValueError(
                f"{name} must have shape ({self.num_envs}, {width}), got {array.shape}"
            )
        if not np.all(np.isfinite(array)):
            raise ValueError(f"{name} contains non-finite values")
        return array

    def _scalar_batch(self, value, name: str) -> np.ndarray:
        array = np.asarray(value, dtype=np.float64).reshape(-1)
        if array.shape != (self.num_envs,):
            raise ValueError(f"{name} must have shape ({self.num_envs},), got {array.shape}")
        if not np.all(np.isfinite(array)):
            raise ValueError(f"{name} contains non-finite values")
        return array

    def _bool_batch(self, value, name: str) -> np.ndarray:
        if value is None:
            raise ValueError(f"{name} is required when the corresponding reward is enabled")
        array = np.asarray(value, dtype=bool).reshape(-1)
        if array.shape != (self.num_envs,):
            raise ValueError(f"{name} must have shape ({self.num_envs},), got {array.shape}")
        return array

    def _closure_batch(self, value) -> np.ndarray:
        closure = self._scalar_batch(value, "finger_closure")
        if np.any(closure < 0.0) or np.any(closure > 1.0):
            raise ValueError("finger_closure must be in [0, 1]")
        return closure

    def _contact_batch(self, value) -> np.ndarray:
        if value is None:
            raise ValueError("finger_contacts is required when contact-dependent rewards are enabled")
        contacts = np.asarray(value, dtype=bool)
        if contacts.ndim != 2 or contacts.shape[0] != self.num_envs or contacts.shape[1] == 0:
            raise ValueError(
                f"finger_contacts must have shape ({self.num_envs}, num_fingers), got {contacts.shape}"
            )
        return contacts

    def update(self, inputs: RewardInputs, severe_collision) -> RewardReport:
        n = self.num_envs
        palm_pos = self._batch(inputs.palm_position_world, 3, "palm_position_world")
        palm_normal = self._batch(inputs.palm_normal_world, 3, "palm_normal_world")
        cube_pos = self._batch(inputs.cube_position_world, 3, "cube_position_world")
        cube_quat = self._batch(inputs.cube_quaternion_xyzw, 4, "cube_quaternion_xyzw")
        if inputs.cube_half_extents is None:
            cube_half_extents = np.broadcast_to(
                self.cube_half_extents, (n, 3)
            ).copy()
        else:
            cube_half_extents = np.asarray(
                inputs.cube_half_extents, dtype=np.float64
            )
            if cube_half_extents.shape == (3,):
                cube_half_extents = np.broadcast_to(
                    cube_half_extents, (n, 3)
                ).copy()
            elif cube_half_extents.shape != (n, 3):
                raise ValueError(
                    "cube_half_extents must have shape (3,) or "
                    f"({n}, 3), got {cube_half_extents.shape}"
                )
            if not np.all(np.isfinite(cube_half_extents)) or np.any(
                cube_half_extents < 0.0
            ):
                raise ValueError(
                    "cube_half_extents must be finite and non-negative"
                )
        if inputs.initial_cube_z is None:
            initial_cube_z = np.full(n, self.initial_cube_z, dtype=np.float64)
        else:
            initial_cube_z = self._scalar_batch(
                inputs.initial_cube_z, "initial_cube_z"
            )
        action = self._batch(inputs.action, self.action_dim, "action")
        previous_action = self._batch(
            inputs.previous_action, self.action_dim, "previous_action"
        )
        severe = np.asarray(severe_collision, dtype=bool).reshape(-1)
        if severe.shape != (n,):
            raise ValueError(f"severe_collision must have shape ({n},), got {severe.shape}")

        surface_distance, alignment = palm_box_alignment_and_distance(
            palm_pos, palm_normal, cube_pos, cube_quat, cube_half_extents
        )
        alignment_gate = np.clip(0.5 * (alignment + 1.0), 0.0, 1.0)
        closeness = np.clip(
            1.0
            - np.maximum(surface_distance, self.config.approach_min_distance)
            / self.config.approach_max_distance,
            0.0,
            1.0,
        )
        potential = alignment_gate * closeness
        previous_potential = np.where(
            np.isnan(self._previous_potential), potential, self._previous_potential
        )

        r_approach = self.config.approach_weight * (potential - previous_potential)
        r_smooth = -self.config.smooth_weight * np.mean(
            (action - previous_action) ** 2, axis=1
        )
        r_collision = -self.config.collision_penalty * severe.astype(np.float64)

        terms = {
            "approach": r_approach,
            "smooth_penalty": r_smooth,
            "collision_penalty": r_collision,
        }

        use_closure = self.config.finger_closure_weight > 0.0
        use_fingertips = self.config.fingertip_distance_weight > 0.0
        use_index_fingertip = self.config.index_fingertip_distance_weight > 0.0
        use_contact = self.config.contact_weight > 0.0
        use_index_contact_bonus = self.config.index_contact_bonus > 0.0
        use_index_success_bonus = self.config.index_success_bonus > 0.0
        use_index_contact_duration = self.config.index_contact_duration_weight > 0.0
        use_grasp = self.config.grasp_weight > 0.0
        use_lift = self.config.lift_weight > 0.0
        use_lift_milestone = self.config.lift_milestone_bonus > 0.0
        use_velocity_penalty = (
            self.config.linear_velocity_penalty_weight > 0.0
            or self.config.angular_velocity_penalty_weight > 0.0
        )
        use_tool0_velocity_penalty = (
            self.config.tool0_linear_velocity_penalty_weight > 0.0
            or self.config.tool0_angular_velocity_penalty_weight > 0.0
        )
        use_hold = self.config.hold_weight > 0.0
        use_success = self.config.success_bonus > 0.0
        use_overlift = self.config.overlift_penalty_weight > 0.0
        use_drop_penalty = self.config.drop_penalty_weight > 0.0

        grasp_valid = None
        if (
            use_closure
            or use_grasp
            or use_lift
            or use_lift_milestone
            or use_velocity_penalty
        ):
            grasp_valid = self._bool_batch(inputs.grasp_valid, "grasp_valid")

        finger_contacts = None
        if (
            use_contact
            or use_index_contact_bonus
            or use_index_success_bonus
            or use_index_contact_duration
        ):
            finger_contacts = self._contact_batch(inputs.finger_contacts)
            if (
                use_index_contact_bonus
                or use_index_success_bonus
                or use_index_contact_duration
            ):
                finger_count = finger_contacts.shape[1]
                if not (0 <= self.index_finger_index < finger_count):
                    raise ValueError(
                        f"index_finger_index={self.index_finger_index} outside {finger_count} fingers"
                    )
                if use_index_contact_bonus or use_index_contact_duration:
                    if not (0 <= self.thumb_finger_index < finger_count):
                        raise ValueError(
                            f"thumb_finger_index={self.thumb_finger_index} outside {finger_count} fingers"
                        )
                    if finger_count < 3:
                        raise ValueError(
                            "index contact rewards require at least three fingers"
                        )

        angle_deg = None
        in_palm_gate = None
        if use_closure or use_fingertips or use_index_fingertip:
            angle_deg = np.degrees(np.arccos(np.clip(alignment, -1.0, 1.0)))
            in_palm_gate = (
                (angle_deg <= self.config.closure_max_angle_deg)
                & (surface_distance < self.config.closure_max_distance - 1e-9)
            )

        if use_closure:
            finger_closure = self._closure_batch(inputs.finger_closure)
            in_gate = in_palm_gate & ~grasp_valid
            valid_history = (
                ~np.isnan(self._previous_closure)
                & in_gate
                & self._previous_in_closure_gate
            )
            closure_progress = np.clip(
                finger_closure / self.config.closure_target, 0.0, 1.0
            )
            previous_closure = np.where(
                valid_history, self._previous_closure, closure_progress
            )
            r_closure = np.where(
                in_gate,
                self.config.finger_closure_weight * (closure_progress - previous_closure),
                0.0,
            )
            terms["finger_closure"] = r_closure
            self._previous_closure = closure_progress.copy()
            self._previous_in_closure_gate = in_gate.copy()

        if use_fingertips or use_index_fingertip:
            pad_positions = inputs.fingertip_pad_positions
            if pad_positions is None:
                raise ValueError(
                    "fingertip_pad_positions is required when fingertip distance reward is enabled"
                )
            pad_positions = np.asarray(pad_positions, dtype=np.float64)
            if (
                pad_positions.ndim != 3
                or pad_positions.shape[0] != n
                or pad_positions.shape[1] < 1
                or pad_positions.shape[2] != 3
            ):
                raise ValueError(
                    "fingertip_pad_positions must have shape "
                    f"({n}, num_fingers, 3), got {pad_positions.shape}"
                )
            if not np.all(np.isfinite(pad_positions)):
                raise ValueError("fingertip_pad_positions contains non-finite values")
            finger_count = pad_positions.shape[1]
            if not (0 <= self.index_finger_index < finger_count):
                raise ValueError(
                    f"index_finger_index={self.index_finger_index} outside {finger_count} fingers"
                )
            if use_fingertips and not (0 <= self.thumb_finger_index < finger_count):
                raise ValueError(
                    f"thumb_finger_index={self.thumb_finger_index} outside {finger_count} fingers"
                )

            tip_distances = np.empty((n, finger_count), dtype=np.float64)
            for env_index in range(n):
                rotation = quat_xyzw_to_matrix(cube_quat[env_index])
                for finger_index in range(finger_count):
                    tip_distances[env_index, finger_index] = point_to_box_surface_distance(
                        pad_positions[env_index, finger_index],
                        cube_pos[env_index],
                        cube_half_extents[env_index],
                        rotation,
                    )
            tip_closeness = np.clip(
                1.0
                - np.maximum(tip_distances, self.config.fingertip_min_distance)
                / self.config.fingertip_max_distance,
                0.0,
                1.0,
            )
            if use_fingertips:
                remaining_indices = [
                    index
                    for index in range(finger_count)
                    if index not in (self.thumb_finger_index, self.index_finger_index)
                ]
                if not remaining_indices:
                    raise ValueError(
                        "fingertip distance reward requires at least three fingers"
                    )
                remaining_max = np.max(tip_closeness[:, remaining_indices], axis=1)
                fingertip_potential = (
                    0.5 * tip_closeness[:, self.thumb_finger_index]
                    + 0.25 * tip_closeness[:, self.index_finger_index]
                    + 0.25 * remaining_max
                )
                valid_history = (
                    ~np.isnan(self._previous_fingertip_potential)
                    & in_palm_gate
                    & self._previous_in_fingertip_gate
                )
                previous_potential = np.where(
                    valid_history, self._previous_fingertip_potential, fingertip_potential
                )
                terms["fingertip_distance"] = np.where(
                    in_palm_gate,
                    self.config.fingertip_distance_weight
                    * (fingertip_potential - previous_potential),
                    0.0,
                )
                self._previous_fingertip_potential = fingertip_potential.copy()
                self._previous_in_fingertip_gate = in_palm_gate.copy()
            if use_index_fingertip:
                index_potential = tip_closeness[:, self.index_finger_index]
                valid_index_history = (
                    ~np.isnan(self._previous_index_fingertip_potential)
                    & in_palm_gate
                    & self._previous_in_index_fingertip_gate
                )
                previous_index_potential = np.where(
                    valid_index_history,
                    self._previous_index_fingertip_potential,
                    index_potential,
                )
                terms["index_fingertip_distance"] = np.where(
                    in_palm_gate,
                    self.config.index_fingertip_distance_weight
                    * (index_potential - previous_index_potential),
                    0.0,
                )
                self._previous_index_fingertip_potential = index_potential.copy()
                self._previous_in_index_fingertip_gate = in_palm_gate.copy()

        if use_contact:
            if (
                self._contacted_fingers is None
                or self._contacted_fingers.shape != finger_contacts.shape
            ):
                self._contacted_fingers = np.zeros_like(finger_contacts, dtype=bool)
            new_contacts = finger_contacts & ~self._contacted_fingers
            terms["contact"] = self.config.contact_weight * np.sum(
                new_contacts, axis=1
            ).astype(np.float64)
            self._contacted_fingers |= finger_contacts

        index_multifinger_contact = None
        if use_index_contact_bonus or use_index_contact_duration:
            index_contact = finger_contacts[:, self.index_finger_index]
            thumb_contact = finger_contacts[:, self.thumb_finger_index]
            other_indices = [
                index
                for index in range(finger_contacts.shape[1])
                if index not in (self.thumb_finger_index, self.index_finger_index)
            ]
            other_contact = np.any(finger_contacts[:, other_indices], axis=1)
            index_multifinger_contact = thumb_contact & index_contact & other_contact

        if use_index_contact_bonus:
            award = index_multifinger_contact & ~self._index_contact_awarded
            terms["index_contact"] = (
                self.config.index_contact_bonus * award.astype(np.float64)
            )
            self._index_contact_awarded |= index_multifinger_contact

        if use_index_contact_duration:
            self._index_contact_streak = np.where(
                index_multifinger_contact, self._index_contact_streak + 1, 0
            )
            active = (
                index_multifinger_contact
                & (
                    self._index_contact_rewarded_steps
                    < self._index_contact_duration_steps
                )
            )
            streak_steps = np.minimum(
                self._index_contact_streak, self._index_contact_duration_steps
            )
            terms["index_contact_duration"] = np.where(
                active,
                self.config.index_contact_duration_weight
                * streak_steps.astype(np.float64),
                0.0,
            )
            self._index_contact_rewarded_steps = np.where(
                active,
                self._index_contact_rewarded_steps + 1,
                self._index_contact_rewarded_steps,
            )

        if use_grasp:
            cube_lift = cube_pos[:, 2] - initial_cube_z
            lift_progress = np.clip(
                cube_lift / self.config.lift_height, 0.0, 1.0
            )
            previous_steps = self._grasp_valid_steps.copy()
            self._grasp_valid_steps += grasp_valid.astype(np.int64)
            base_decay = np.power(self.config.grasp_decay, previous_steps)
            table_fraction = self.config.grasp_table_fraction
            grasp_base = (
                self.config.grasp_weight * table_fraction * base_decay
            )
            lifted_mask = grasp_valid & (
                cube_lift >= self.config.grasp_lift_threshold
            )
            previous_lift_steps = self._grasp_lift_valid_steps.copy()
            self._grasp_lift_valid_steps += lifted_mask.astype(np.int64)
            lift_decay = np.power(self.config.grasp_decay, previous_lift_steps)
            grasp_lift = (
                self.config.grasp_weight
                * (1.0 - table_fraction)
                * lift_progress
                * lift_decay
            )
            terms["grasp_base"] = np.where(grasp_valid, grasp_base, 0.0)
            terms["grasp_lift"] = np.where(grasp_valid, grasp_lift, 0.0)

        if use_lift:
            lift_progress = np.clip(
                (cube_pos[:, 2] - initial_cube_z) / self.config.lift_height,
                0.0,
                1.0,
            )
            lift_potential = lift_progress * grasp_valid.astype(np.float64)
            terms["lift"] = self.config.lift_weight * (
                lift_potential - self._previous_lift_potential
            )
            self._previous_lift_potential = lift_potential.copy()

        if use_lift_milestone:
            cube_lift = cube_pos[:, 2] - initial_cube_z
            reached = grasp_valid & (
                cube_lift >= self.config.lift_height - 1e-9
            )
            award_milestone = reached & ~self._lift_milestone_awarded
            terms["lift_milestone"] = (
                self.config.lift_milestone_bonus
                * award_milestone.astype(np.float64)
            )
            self._lift_milestone_awarded |= award_milestone

        if use_velocity_penalty:
            if (
                inputs.cube_linear_velocity is None
                or inputs.cube_angular_velocity is None
            ):
                raise ValueError(
                    "cube_linear_velocity and cube_angular_velocity are required "
                    "when velocity penalties are enabled"
                )
            linear_velocity = self._batch(
                inputs.cube_linear_velocity, 3, "cube_linear_velocity"
            )
            angular_velocity = self._batch(
                inputs.cube_angular_velocity, 3, "cube_angular_velocity"
            )
            linear_speed = np.linalg.norm(linear_velocity, axis=1)
            angular_speed = np.linalg.norm(angular_velocity, axis=1)
            linear_excess = np.clip(
                linear_speed / self.config.linear_velocity_scale, 0.0, 1.0
            )
            angular_excess = np.clip(
                angular_speed / self.config.angular_velocity_scale, 0.0, 1.0
            )
            cube_lift = cube_pos[:, 2] - initial_cube_z
            velocity_gate = grasp_valid & (
                cube_lift >= self.config.grasp_lift_threshold
            )
            terms["velocity_penalty"] = np.where(
                velocity_gate,
                -self.config.linear_velocity_penalty_weight * linear_excess**2
                - self.config.angular_velocity_penalty_weight * angular_excess**2,
                0.0,
            )

        if use_tool0_velocity_penalty:
            if (
                inputs.tool0_linear_velocity is None
                or inputs.tool0_angular_velocity is None
            ):
                raise ValueError(
                    "tool0_linear_velocity and tool0_angular_velocity are required "
                    "when tool0 velocity penalties are enabled"
                )
            tool0_linear_velocity = self._batch(
                inputs.tool0_linear_velocity, 3, "tool0_linear_velocity"
            )
            tool0_angular_velocity = self._batch(
                inputs.tool0_angular_velocity, 3, "tool0_angular_velocity"
            )
            tool0_linear_excess = np.clip(
                np.linalg.norm(tool0_linear_velocity, axis=1)
                / self.config.tool0_linear_velocity_scale,
                0.0,
                1.0,
            )
            tool0_angular_excess = np.clip(
                np.linalg.norm(tool0_angular_velocity, axis=1)
                / self.config.tool0_angular_velocity_scale,
                0.0,
                1.0,
            )
            terms["tool0_velocity_penalty"] = (
                -self.config.tool0_linear_velocity_penalty_weight
                * tool0_linear_excess**2
                - self.config.tool0_angular_velocity_penalty_weight
                * tool0_angular_excess**2
            )

        if use_overlift:
            cube_lift = cube_pos[:, 2] - initial_cube_z
            excess = np.clip(
                (cube_lift - self.config.overlift_height) / self.config.overlift_span,
                0.0,
                1.0,
            )
            terms["overlift_penalty"] = (
                -self.config.overlift_penalty_weight * excess**2
            )

        if use_drop_penalty:
            drop_failed = self._bool_batch(inputs.drop_failed, "drop_failed")
            terms["drop_penalty"] = (
                -self.config.drop_penalty_weight
                * drop_failed.astype(np.float64)
            )

        if use_hold:
            stable = self._bool_batch(inputs.stable, "stable")
            terms["hold"] = self.config.hold_weight * stable.astype(np.float64)

        if use_success:
            success = self._bool_batch(inputs.success, "success")
            award_success = success & ~self._success_awarded
            terms["success"] = self.config.success_bonus * award_success.astype(np.float64)
            self._success_awarded |= award_success

        if use_index_success_bonus:
            success = self._bool_batch(inputs.success, "success")
            index_contact = finger_contacts[:, self.index_finger_index]
            award = success & index_contact & ~self._index_success_awarded
            terms["index_success"] = (
                self.config.index_success_bonus * award.astype(np.float64)
            )
            self._index_success_awarded |= success

        total = np.sum(np.stack(list(terms.values()), axis=0), axis=0)
        self._previous_potential = potential.copy()

        return RewardReport(
            rewards=total.astype(np.float32),
            terms={name: value.astype(np.float32) for name, value in terms.items()},
        )