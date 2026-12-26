"""Geometry helpers for rewards and proximity sensing."""

from __future__ import annotations
# 让当前文件中所有的类型注解变成延迟求值的字符串，而不是在函数/类定义时立即求值。

import numpy as np

from grasp_rl.quaternion import quat_xyzw_to_matrix


def _vec3(value) -> np.ndarray:
    vector = np.asarray(value, dtype=np.float64)
    if vector.shape != (3,):
        raise ValueError(f"expected shape (3,), got {vector.shape}")
    return vector


def _rotation(value) -> np.ndarray | None:
    if value is None:
        return None
    rotation = np.asarray(value, dtype=np.float64)
    if rotation.shape != (3, 3):
        raise ValueError(f"expected rotation shape (3, 3), got {rotation.shape}")
    return rotation


def point_to_box_surface_distance(point, center, half_extents, rotation=None) -> float:
    """Return distance from a point to an oriented box surface; inside is zero."""
    point = _vec3(point)
    center = _vec3(center)
    half = _vec3(half_extents)
    if np.any(half < 0.0):
        raise ValueError("half_extents must be non-negative")
    rotation_matrix = _rotation(rotation)
    local = point - center
    if rotation_matrix is not None:
        local = rotation_matrix.T @ local
    outside = np.maximum(np.abs(local) - half, 0.0)
    return float(np.linalg.norm(outside))


def ray_aabb_distance(origin, direction, center, half_extents, max_distance: float, rotation=None) -> float:
    """Return the nearest box hit distance, or max_distance if no hit."""
    origin = _vec3(origin)
    direction = _vec3(direction)
    center = _vec3(center)
    half = _vec3(half_extents)
    if np.any(half < 0.0):
        raise ValueError("half_extents must be non-negative")
    if max_distance <= 0.0:
        raise ValueError("max_distance must be positive")
    norm = float(np.linalg.norm(direction))
    if norm < 1e-12:
        raise ValueError("direction must be non-zero")
    direction = direction / norm
    rotation_matrix = _rotation(rotation)
    local_origin = origin - center
    if rotation_matrix is not None:
        local_origin = rotation_matrix.T @ local_origin
        direction = rotation_matrix.T @ direction

    t_min = 0.0
    t_max = float(max_distance)
    for axis in range(3):
        if abs(direction[axis]) < 1e-12:
            if local_origin[axis] < -half[axis] or local_origin[axis] > half[axis]:
                return float(max_distance)
            continue
        t1 = (-half[axis] - local_origin[axis]) / direction[axis]
        t2 = (half[axis] - local_origin[axis]) / direction[axis]
        near, far = min(t1, t2), max(t1, t2)
        t_min = max(t_min, near)
        t_max = min(t_max, far)
        if t_min > t_max:
            return float(max_distance)
    return float(np.clip(t_min, 0.0, max_distance))
def palm_box_alignment_and_distance(
    palm_positions,
    palm_normals,
    cube_positions,
    cube_quaternions,
    cube_half_extents,
):
    """Return palm-to-box surface distances and palm-normal alignment cosines."""
    palm = np.asarray(palm_positions, dtype=np.float64)
    normals = np.asarray(palm_normals, dtype=np.float64)
    cubes = np.asarray(cube_positions, dtype=np.float64)
    quats = np.asarray(cube_quaternions, dtype=np.float64)
    if palm.ndim != 2 or palm.shape[1] != 3:
        raise ValueError(f"palm_positions must have shape (N, 3), got {palm.shape}")
    count = palm.shape[0]
    if normals.shape != (count, 3):
        raise ValueError(f"palm_normals must have shape ({count}, 3), got {normals.shape}")
    if cubes.shape != (count, 3):
        raise ValueError(f"cube_positions must have shape ({count}, 3), got {cubes.shape}")
    if quats.shape != (count, 4):
        raise ValueError(f"cube_quaternions must have shape ({count}, 4), got {quats.shape}")
    half = np.asarray(cube_half_extents, dtype=np.float64)
    if half.shape == (3,):
        half = np.broadcast_to(half, (count, 3))
    elif half.shape != (count, 3):
        raise ValueError(
            f"cube_half_extents must have shape (3,) or ({count}, 3), got {half.shape}"
        )
    if not np.all(np.isfinite(half)) or np.any(half < 0.0):
        raise ValueError("cube_half_extents must be finite and non-negative")
    for name, array in (
        ("palm_positions", palm),
        ("palm_normals", normals),
        ("cube_positions", cubes),
        ("cube_quaternions", quats),
    ):
        if not np.all(np.isfinite(array)):
            raise ValueError(f"{name} contains non-finite values")

    normal_norm = np.linalg.norm(normals, axis=1, keepdims=True)
    normal_unit = np.divide(
        normals,
        normal_norm,
        out=np.zeros_like(normals),
        where=normal_norm > 1e-12,
    )
    to_cube = cubes - palm
    distance_to_center = np.linalg.norm(to_cube, axis=1)
    to_cube_unit = np.divide(
        to_cube,
        distance_to_center[:, None],
        out=np.zeros_like(to_cube),
        where=distance_to_center[:, None] > 1e-12,
    )
    alignment = np.sum(normal_unit * to_cube_unit, axis=1)
    alignment = np.where(distance_to_center > 1e-12, alignment, 1.0)
    alignment = np.clip(alignment, -1.0, 1.0)

    surface_distance = np.empty(count, dtype=np.float64)
    for env_index in range(count):
        rotation = quat_xyzw_to_matrix(quats[env_index])
        surface_distance[env_index] = point_to_box_surface_distance(
            palm[env_index], cubes[env_index], half[env_index], rotation
        )
    return surface_distance, alignment