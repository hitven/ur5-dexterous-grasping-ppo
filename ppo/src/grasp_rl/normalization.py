"""Fixed linear normalization for the selected observation groups."""

from __future__ import annotations

import numpy as np


def _same_shape(a, b) -> tuple[np.ndarray, np.ndarray]:
    aa = np.asarray(a, dtype=np.float32)
    bb = np.asarray(b, dtype=np.float32)
    if aa.shape != bb.shape:
        raise ValueError(f"shape mismatch: {aa.shape} != {bb.shape}")
    return aa, bb


def normalize_joint_positions(q, lower, upper) -> np.ndarray:
    q, lower = _same_shape(q, lower)
    _, upper = _same_shape(q, upper)
    if np.any(upper <= lower):
        raise ValueError("upper joint limits must exceed lower limits")
    normalized = 2.0 * (q - lower) / (upper - lower) - 1.0 # 关节位置归一化到[-1,1]
    return np.clip(normalized, -1.0, 1.0).astype(np.float32)


def normalize_joint_velocities(qdot, velocity_limits) -> np.ndarray:
    qdot, velocity_limits = _same_shape(qdot, velocity_limits)
    if np.any(velocity_limits <= 0.0):
        raise ValueError("velocity limits must be positive")
    return np.clip(qdot / velocity_limits, -1.0, 1.0).astype(np.float32) # 关节速度归一化到[-1,1]


def normalize_proximity_distances(distances, max_distance: float = 0.10) -> np.ndarray:
    if max_distance <= 0.0:
        raise ValueError("max_distance must be positive")
    values = np.asarray(distances, dtype=np.float32)
    return np.clip(values / float(max_distance), 0.0, 1.0).astype(np.float32) # 近接距离归一化到[0,1]