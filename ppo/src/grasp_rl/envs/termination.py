"""Configurable pregrasp and grasp episode termination."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class TerminationConfig:
    mode: str = "pregrasp"
    max_steps: int = 240

    # Pregrasp thresholds are also used as the finger-closure reward gate.
    pregrasp_angle_threshold_deg: float = 30.0
    pregrasp_distance_threshold: float = 0.12
    pregrasp_hold_steps: int = 15

    # Grasp-mode success thresholds.
    grasp_lift_height: float = 0.04
    grasp_stable_steps: int = 15
    drop_detect_height: float = 0.08
    drop_fail_steps: int = 9
    initial_cube_z: float = 0.827

    table_top_z: float = 0.800
    table_half_x: float = 0.7
    table_half_y: float = 1.0


@dataclass(frozen=True)
class TerminationReport:
    dones: np.ndarray
    truncated: np.ndarray
    success: np.ndarray
    failed: np.ndarray
    timeout: np.ndarray
    dropped: np.ndarray
    out_of_bounds: np.ndarray
    severe_collision: np.ndarray
    drop_failed: np.ndarray
    pregrasp_reached: np.ndarray
    pregrasp_hold_steps: np.ndarray
    pregrasp_angle_deg: np.ndarray
    pregrasp_distance: np.ndarray
    stable: np.ndarray
    grasp_hold_steps: np.ndarray
    reasons: tuple


class TerminationManager:
    """Track mode-specific success holds and decide per-environment termination."""

    def __init__(self, config: TerminationConfig, num_envs: int):
        if num_envs <= 0:
            raise ValueError("num_envs must be positive")
        mode = str(config.mode).strip().lower()
        if mode not in ("pregrasp", "grasp"):
            raise ValueError("termination mode must be 'pregrasp' or 'grasp'")
        if (
            config.max_steps <= 0
            or config.pregrasp_hold_steps <= 0
            or config.grasp_stable_steps <= 0
        ):
            raise ValueError(
                "max_steps, pregrasp_hold_steps, and grasp_stable_steps must be positive"
            )
        if not (0.0 < config.pregrasp_angle_threshold_deg <= 180.0):
            raise ValueError("pregrasp_angle_threshold_deg must be in (0, 180]")
        if config.pregrasp_distance_threshold <= 0.0:
            raise ValueError("pregrasp_distance_threshold must be positive")
        if config.grasp_lift_height <= 0.0:
            raise ValueError("grasp_lift_height must be positive")
        if config.drop_detect_height <= 0.0:
            raise ValueError("drop_detect_height must be positive")
        if config.drop_fail_steps <= 0:
            raise ValueError("drop_fail_steps must be positive")
        if config.table_half_x <= 0.0 or config.table_half_y <= 0.0:
            raise ValueError("table_half_x and table_half_y must be positive")

        self.config = config
        self.mode = mode
        self.num_envs = int(num_envs)
        self._pregrasp_cos_threshold = float(
            np.cos(np.deg2rad(config.pregrasp_angle_threshold_deg))
        )
        self._pregrasp_hold_steps = np.zeros(self.num_envs, dtype=np.int32)
        self._grasp_hold_steps = np.zeros(self.num_envs, dtype=np.int32)
        self._drop_armed = np.zeros(self.num_envs, dtype=bool)
        self._drop_fail_counter = np.zeros(self.num_envs, dtype=np.int32)

    def reset(self, env_ids=None) -> None:
        if env_ids is None:
            self._pregrasp_hold_steps[:] = 0
            self._grasp_hold_steps[:] = 0
            self._drop_armed[:] = False
            self._drop_fail_counter[:] = 0
            return
        indices = np.asarray(env_ids, dtype=np.int64)
        if indices.ndim != 1 or np.any(indices < 0) or np.any(indices >= self.num_envs):
            raise ValueError("env_ids must be a 1D array of valid environment indices")
        self._pregrasp_hold_steps[indices] = 0
        self._grasp_hold_steps[indices] = 0
        self._drop_armed[indices] = False
        self._drop_fail_counter[indices] = 0

    @staticmethod
    def _batch_vector(value, width: int, name: str, num_envs: int) -> np.ndarray:
        array = np.asarray(value, dtype=np.float64)
        if array.shape != (num_envs, width):
            raise ValueError(
                f"{name} must have shape ({num_envs}, {width}), got {array.shape}"
            )
        if not np.all(np.isfinite(array)):
            raise ValueError(f"{name} contains non-finite values")
        return array

    @staticmethod
    def _batch_scalar(value, name: str, num_envs: int) -> np.ndarray:
        array = np.asarray(value, dtype=np.float64).reshape(-1)
        if array.shape != (num_envs,):
            raise ValueError(f"{name} must have shape ({num_envs},), got {array.shape}")
        if not np.all(np.isfinite(array)):
            raise ValueError(f"{name} contains non-finite values")
        return array

    def update(
        self,
        step_counts,
        cube_positions,
        severe_collision,
        pregrasp_distances,
        pregrasp_alignments,
        grasp_valid=None,
        finger_contact_counts=None,
        initial_cube_z=None,
    ) -> TerminationReport:
        n = self.num_envs
        steps = np.asarray(step_counts, dtype=np.int64).reshape(-1)
        if steps.shape != (n,):
            raise ValueError(f"step_counts must have shape ({n},), got {steps.shape}")
        cube_pos = self._batch_vector(cube_positions, 3, "cube_positions", n)
        severe = np.asarray(severe_collision, dtype=bool).reshape(-1)
        distances = self._batch_scalar(pregrasp_distances, "pregrasp_distances", n)
        alignments = np.clip(
            self._batch_scalar(pregrasp_alignments, "pregrasp_alignments", n),
            -1.0,
            1.0,
        )
        if severe.shape != (n,):
            raise ValueError(
                f"severe_collision must have shape ({n},), got {severe.shape}"
            )
        if np.any(distances < 0.0):
            raise ValueError("pregrasp_distances must be non-negative")
        if initial_cube_z is None:
            initial_z = np.full(n, self.config.initial_cube_z, dtype=np.float64)
        else:
            initial_z = self._batch_scalar(initial_cube_z, "initial_cube_z", n)

        pregrasp_angle_deg = np.degrees(np.arccos(alignments))
        pregrasp_reached = (
            alignments >= self._pregrasp_cos_threshold
        ) & (distances <= self.config.pregrasp_distance_threshold)
        self._pregrasp_hold_steps = np.where(
            pregrasp_reached, self._pregrasp_hold_steps + 1, 0
        )
        pregrasp_hold_steps = self._pregrasp_hold_steps.copy()

        dropped = cube_pos[:, 2] < self.config.table_top_z
        out_of_bounds = (
            (np.abs(cube_pos[:, 0]) > self.config.table_half_x)
            | (np.abs(cube_pos[:, 1]) > self.config.table_half_y)
        )
        drop_failed = np.zeros(n, dtype=bool)
        timeout = steps >= self.config.max_steps

        if self.mode == "pregrasp":
            stable = np.zeros(n, dtype=bool)
            grasp_hold_steps = np.zeros(n, dtype=np.int32)
            failed = dropped | out_of_bounds | severe
            success = (pregrasp_hold_steps >= self.config.pregrasp_hold_steps) & ~failed
        else:
            if grasp_valid is None:
                raise ValueError("grasp termination mode requires grasp_valid")
            if finger_contact_counts is None:
                raise ValueError(
                    "grasp termination mode requires finger_contact_counts"
                )
            grasp = np.asarray(grasp_valid, dtype=bool).reshape(-1)
            if grasp.shape != (n,):
                raise ValueError(f"grasp_valid must have shape ({n},), got {grasp.shape}")
            contacts = np.asarray(finger_contact_counts, dtype=np.int64).reshape(-1)
            if contacts.shape != (n,):
                raise ValueError(
                    f"finger_contact_counts must have shape ({n},), got {contacts.shape}"
                )
            if np.any(contacts < 0):
                raise ValueError("finger_contact_counts must be non-negative")
            above_threshold = (
                cube_pos[:, 2]
                >= initial_z + self.config.grasp_lift_height
            )
            stable = above_threshold & grasp
            self._grasp_hold_steps = np.where(stable, self._grasp_hold_steps + 1, 0)
            grasp_hold_steps = self._grasp_hold_steps.copy()

            cube_lift = cube_pos[:, 2] - initial_z
            self._drop_armed |= (
                cube_lift >= self.config.drop_detect_height
            ) & (contacts > 0)
            drop_active = self._drop_armed & (contacts == 0)
            self._drop_fail_counter = np.where(
                drop_active, self._drop_fail_counter + 1, 0
            )
            drop_failed = self._drop_fail_counter >= self.config.drop_fail_steps
            failed = dropped | out_of_bounds | severe | drop_failed
            success = (grasp_hold_steps >= self.config.grasp_stable_steps) & ~failed

        truncated = timeout & ~success & ~failed
        dones = success | failed | timeout

        reasons = []
        for i in range(n):
            if success[i]:
                reasons.append("success")
            elif dropped[i]:
                reasons.append("dropped")
            elif drop_failed[i]:
                reasons.append("drop_failed")
            elif out_of_bounds[i]:
                reasons.append("out_of_bounds")
            elif severe[i]:
                reasons.append("severe_collision")
            elif timeout[i]:
                reasons.append("timeout")
            else:
                reasons.append("running")

        return TerminationReport(
            dones=dones,
            truncated=truncated,
            success=success,
            failed=failed,
            timeout=timeout,
            dropped=dropped,
            out_of_bounds=out_of_bounds,
            severe_collision=severe,
            drop_failed=drop_failed,
            pregrasp_reached=pregrasp_reached,
            pregrasp_hold_steps=pregrasp_hold_steps,
            pregrasp_angle_deg=pregrasp_angle_deg,
            pregrasp_distance=distances,
            stable=stable,
            grasp_hold_steps=grasp_hold_steps,
            reasons=tuple(reasons),
        )