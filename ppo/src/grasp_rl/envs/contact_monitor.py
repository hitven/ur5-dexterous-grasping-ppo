"""Classify rigid-body contacts into finger contacts and collision candidates."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np


@dataclass(frozen=True)
class ContactReport:
    finger_forces: np.ndarray
    finger_contacts: np.ndarray
    valid_finger_count: np.ndarray
    grasp_valid: np.ndarray
    hand_table_forces: np.ndarray
    arm_table_forces: np.ndarray
    arm_cube_forces: np.ndarray
    hand_table_collision: np.ndarray
    arm_table_collision: np.ndarray
    arm_cube_collision: np.ndarray
    severe_collision: np.ndarray


class ContactMonitor:
    """Convert pair-specific contact forces (RigidContact lambda) into grasp signals."""

    def __init__(
        self,
        num_envs: int,
        finger_body_indices: Mapping[str, int],
        hand_body_indices,
        arm_body_indices,
        cube_body_index: int,
        table_body_index: int,
        finger_force_threshold: float = 0.5,
        hand_table_force_threshold: float = 10.0,
        arm_table_force_threshold: float = 50.0,
        arm_cube_force_threshold: float = 20.0,
        sustain_steps: int = 3,
    ):
        if num_envs <= 0:
            raise ValueError("num_envs must be positive")
        if sustain_steps <= 0:
            raise ValueError("sustain_steps must be positive")
        self.num_envs = int(num_envs)
        self.finger_names = tuple(finger_body_indices.keys())
        if "thumb" not in self.finger_names:
            raise ValueError("finger_body_indices must contain 'thumb'")
        if len(self.finger_names) < 2:
            raise ValueError("at least two finger bodies are required")
        self._thumb_index = self.finger_names.index("thumb")
        self._other_finger_indices = tuple(
            index for index, name in enumerate(self.finger_names) if name != "thumb"
        )
        self.finger_body_indices = tuple(int(finger_body_indices[name]) for name in self.finger_names)
        self.hand_body_indices = tuple(int(index) for index in hand_body_indices)
        self.arm_body_indices = tuple(int(index) for index in arm_body_indices)
        self.cube_body_index = int(cube_body_index)
        self.table_body_index = int(table_body_index)
        if self.cube_body_index == self.table_body_index:
            raise ValueError("cube and table body indices must differ")
        if set(self.hand_body_indices) & set(self.arm_body_indices):
            raise ValueError("hand and arm body indices must be disjoint")
        self.finger_force_threshold = float(finger_force_threshold)
        self.hand_table_force_threshold = float(hand_table_force_threshold)
        self.arm_table_force_threshold = float(arm_table_force_threshold)
        self.arm_cube_force_threshold = float(arm_cube_force_threshold)
        self.sustain_steps = int(sustain_steps)

        self._finger_lookup = {body: i for i, body in enumerate(self.finger_body_indices)}
        self._hand_set = set(self.hand_body_indices)
        self._arm_set = set(self.arm_body_indices)
        self._hand_table_steps = np.zeros(self.num_envs, dtype=np.int32)
        self._arm_table_steps = np.zeros(self.num_envs, dtype=np.int32)
        self._arm_cube_steps = np.zeros(self.num_envs, dtype=np.int32)

    def reset(self, env_ids=None) -> None:
        if env_ids is None:
            self._hand_table_steps[:] = 0
            self._arm_table_steps[:] = 0
            self._arm_cube_steps[:] = 0
            return
        indices = np.asarray(env_ids, dtype=np.int64)
        if indices.ndim != 1 or np.any(indices < 0) or np.any(indices >= self.num_envs):
            raise ValueError("env_ids must be a 1D array of valid environment indices")
        self._hand_table_steps[indices] = 0
        self._arm_table_steps[indices] = 0
        self._arm_cube_steps[indices] = 0

    def update(
        self,
        env_indices,
        local_body_a,
        local_body_b,
        normal_forces,
        reset_mask=None,
    ) -> ContactReport:
        envs = np.asarray(env_indices, dtype=np.int64).reshape(-1)
        body_a = np.asarray(local_body_a, dtype=np.int64).reshape(-1)
        body_b = np.asarray(local_body_b, dtype=np.int64).reshape(-1)
        forces = np.asarray(normal_forces, dtype=np.float64).reshape(-1)
        if not (len(envs) == len(body_a) == len(body_b) == len(forces)):
            raise ValueError("contact arrays must have the same length")
        if len(envs) and (np.any(envs < 0) or np.any(envs >= self.num_envs)):
            raise ValueError("contact env index out of range")
        if reset_mask is not None:
            mask = np.asarray(reset_mask, dtype=bool)
            if mask.shape != (self.num_envs,):
                raise ValueError("reset_mask must have shape (num_envs,)")
            if np.any(mask):
                self._hand_table_steps[mask] = 0
                self._arm_table_steps[mask] = 0
                self._arm_cube_steps[mask] = 0

        finger_forces = np.zeros((self.num_envs, len(self.finger_body_indices)), dtype=np.float64)
        hand_table_forces = np.zeros(self.num_envs, dtype=np.float64)
        arm_table_forces = np.zeros(self.num_envs, dtype=np.float64)
        arm_cube_forces = np.zeros(self.num_envs, dtype=np.float64)

        for env_idx, a, b, force in zip(envs, body_a, body_b, forces):
            env_idx = int(env_idx)
            a, b = int(a), int(b)
            magnitude = abs(float(force))
            finger_a = self._finger_lookup.get(a)
            finger_b = self._finger_lookup.get(b)
            if finger_a is not None and b == self.cube_body_index:
                finger_forces[env_idx, finger_a] += magnitude
            elif finger_b is not None and a == self.cube_body_index:
                finger_forces[env_idx, finger_b] += magnitude

            if (a in self._hand_set and b == self.table_body_index) or (
                b in self._hand_set and a == self.table_body_index
            ):
                hand_table_forces[env_idx] += magnitude
            if (a in self._arm_set and b == self.table_body_index) or (
                b in self._arm_set and a == self.table_body_index
            ):
                arm_table_forces[env_idx] += magnitude
            if (a in self._arm_set and b == self.cube_body_index) or (
                b in self._arm_set and a == self.cube_body_index
            ):
                arm_cube_forces[env_idx] += magnitude

        finger_contacts = finger_forces >= self.finger_force_threshold
        valid_finger_count = finger_contacts.sum(axis=1).astype(np.int32)
        thumb_contact = finger_contacts[:, self._thumb_index]
        other_contact = np.any(finger_contacts[:, self._other_finger_indices], axis=1)
        grasp_valid = thumb_contact & other_contact
        self._hand_table_steps = np.where(
            hand_table_forces >= self.hand_table_force_threshold, self._hand_table_steps + 1, 0
        )
        self._arm_table_steps = np.where(
            arm_table_forces >= self.arm_table_force_threshold, self._arm_table_steps + 1, 0
        )
        self._arm_cube_steps = np.where(
            arm_cube_forces >= self.arm_cube_force_threshold, self._arm_cube_steps + 1, 0
        )
        hand_table_collision = self._hand_table_steps >= self.sustain_steps
        arm_table_collision = self._arm_table_steps >= self.sustain_steps
        arm_cube_collision = self._arm_cube_steps >= self.sustain_steps
        severe_collision = hand_table_collision | arm_table_collision | arm_cube_collision
        return ContactReport(
            finger_forces=finger_forces.astype(np.float32),
            finger_contacts=finger_contacts,
            valid_finger_count=valid_finger_count,
            grasp_valid=grasp_valid,
            hand_table_forces=hand_table_forces.astype(np.float32),
            arm_table_forces=arm_table_forces.astype(np.float32),
            arm_cube_forces=arm_cube_forces.astype(np.float32),
            hand_table_collision=hand_table_collision,
            arm_table_collision=arm_table_collision,
            arm_cube_collision=arm_cube_collision,
            severe_collision=severe_collision,
        )