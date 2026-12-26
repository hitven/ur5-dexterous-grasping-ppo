"""Palm proximity sensor simulation using 24 Link20-local sensor points."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from grasp_rl.geometry import ray_aabb_distance
from grasp_rl.quaternion import quat_xyzw_to_matrix


class PalmProximitySensor:
    """Measure nearest ray distance along Link20 local +X for 24 sensors."""

    def __init__(self, sensor_local_points, max_distance: float = 0.10):
        points = np.asarray(sensor_local_points, dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError(f"sensor_local_points must have shape (N, 3), got {points.shape}")
        if len(points) != 24:
            raise ValueError(f"expected 24 palm sensors, got {len(points)}")
        if max_distance <= 0.0:
            raise ValueError("max_distance must be positive")
        self.sensor_local_points = points
        self.max_distance = float(max_distance)

    @property
    def sensor_count(self) -> int:
        return len(self.sensor_local_points)

    @classmethod
    def from_json(cls, path, max_distance: float = 0.10):
        sensor_path = Path(path)
        data = json.loads(sensor_path.read_text(encoding="utf-8"))
        if "Link20" not in data:
            raise ValueError(f"sensor file missing Link20 array: {sensor_path}")
        return cls(data["Link20"], max_distance=max_distance)

    def measure(
        self,
        palm_position,
        palm_quaternion,
        cube_center,
        cube_quaternion,
        cube_half_extents,
    ) -> np.ndarray:
        return self.measure_batch(
            np.asarray(palm_position, dtype=np.float64)[None, :],
            np.asarray(palm_quaternion, dtype=np.float64)[None, :],
            np.asarray(cube_center, dtype=np.float64)[None, :],
            np.asarray(cube_quaternion, dtype=np.float64)[None, :],
            np.asarray(cube_half_extents, dtype=np.float64),
        )[0]

    def measure_batch(
        self,
        palm_positions,
        palm_quaternions,
        cube_centers,
        cube_quaternions,
        cube_half_extents,
    ) -> np.ndarray:
        palm_positions = np.asarray(palm_positions, dtype=np.float64)
        palm_quaternions = np.asarray(palm_quaternions, dtype=np.float64)
        cube_centers = np.asarray(cube_centers, dtype=np.float64)
        cube_quaternions = np.asarray(cube_quaternions, dtype=np.float64)
        if palm_positions.ndim != 2 or palm_positions.shape[1] != 3:
            raise ValueError("palm_positions must have shape (N, 3)")
        n = palm_positions.shape[0]
        if palm_quaternions.shape != (n, 4) or cube_centers.shape != (n, 3) or cube_quaternions.shape != (n, 4):
            raise ValueError("batch arrays must have shapes (N, 3)/(N, 4)")
        half = np.asarray(cube_half_extents, dtype=np.float64)
        if half.shape == (3,):
            half = np.broadcast_to(half, (n, 3))
        elif half.shape != (n, 3):
            raise ValueError("cube_half_extents must have shape (3,) or (N, 3)")

        output = np.empty((n, self.sensor_count), dtype=np.float32)
        for env_index in range(n):
            rotation = quat_xyzw_to_matrix(palm_quaternions[env_index])
            cube_rotation = quat_xyzw_to_matrix(cube_quaternions[env_index])
            normal = rotation @ np.array([1.0, 0.0, 0.0])
            sensor_world = palm_positions[env_index] + self.sensor_local_points @ rotation.T
            for sensor_index, origin in enumerate(sensor_world):
                output[env_index, sensor_index] = ray_aabb_distance(
                    origin,
                    normal,
                    cube_centers[env_index],
                    half[env_index],
                    self.max_distance,
                    rotation=cube_rotation,
                )
        return output