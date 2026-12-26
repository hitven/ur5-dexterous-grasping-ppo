"""Quaternion helpers using xyzw ordering."""

from __future__ import annotations

import numpy as np


def normalize_quaternion(q) -> np.ndarray:
    quat = np.asarray(q, dtype=np.float64)
    if quat.shape != (4,):
        raise ValueError(f"expected quaternion shape (4,), got {quat.shape}")
    norm = float(np.linalg.norm(quat))
    if norm < 1e-12:
        raise ValueError("cannot normalize zero quaternion")
    return quat / norm


def canonical_quaternion(q) -> np.ndarray:
    """Normalize and choose a sign so w >= 0, with deterministic 180-degree tie-break."""
    quat = normalize_quaternion(q)
    if quat[3] < -1e-12:
        return -quat
    if abs(quat[3]) <= 1e-12:
        for component in quat[:3]:
            if abs(component) > 1e-12:
                if component < 0.0:
                    return -quat
                break
    return quat


def quat_multiply(q1, q2) -> np.ndarray:
    q1 = np.asarray(q1, dtype=np.float64)
    q2 = np.asarray(q2, dtype=np.float64)
    if q1.shape != (4,) or q2.shape != (4,):
        raise ValueError("quaternions must have shape (4,)")
    x1, y1, z1, w1 = q1
    x2, y2, z2, w2 = q2
    return np.array(
        [
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        ],
        dtype=np.float64,
    )


def quat_conjugate(q) -> np.ndarray:
    quat = normalize_quaternion(q)
    return np.array([-quat[0], -quat[1], -quat[2], quat[3]], dtype=np.float64)


def quat_xyzw_to_matrix(q) -> np.ndarray:
    x, y, z, w = normalize_quaternion(q)
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def rotate_vector(q, vector) -> np.ndarray:
    vector = np.asarray(vector, dtype=np.float64)
    if vector.shape != (3,):
        raise ValueError(f"expected vector shape (3,), got {vector.shape}")
    return quat_xyzw_to_matrix(q) @ vector


def relative_quaternion(parent_q, child_q) -> np.ndarray:
    """Return child orientation expressed in parent frame."""
    result = quat_multiply(quat_conjugate(parent_q), normalize_quaternion(child_q))
    return normalize_quaternion(result)