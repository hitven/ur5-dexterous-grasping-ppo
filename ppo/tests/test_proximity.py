import math
import unittest
from pathlib import Path

import numpy as np

from grasp_rl.sensors.proximity import PalmProximitySensor


ROOT = Path(__file__).resolve().parents[2]
SENSOR_PATH = ROOT / "ppo" / "assets" / "palm_sensors_hw.json"


class PalmProximitySensorTest(unittest.TestCase):
    def setUp(self):
        self.sensor = PalmProximitySensor.from_json(SENSOR_PATH, max_distance=0.10)
        self.half = np.array([0.025, 0.025, 0.025], dtype=float)

    def test_loads_24_sensors(self):
        self.assertEqual(self.sensor.sensor_count, 24)
        self.assertEqual(self.sensor.sensor_local_points.shape, (24, 3))

    def test_identity_pose_ray_distances(self):
        distances = self.sensor.measure(
            palm_position=[0.0, 0.0, 0.0],
            palm_quaternion=[0.0, 0.0, 0.0, 1.0],
            cube_center=[0.12, 0.007, 0.167],
            cube_quaternion=[0.0, 0.0, 0.0, 1.0],
            cube_half_extents=self.half,
        )
        self.assertEqual(distances.shape, (24,))
        self.assertAlmostEqual(float(distances[0]), 0.086, places=6)
        self.assertAlmostEqual(float(distances[4]), 0.10, places=6)
        self.assertTrue(np.all(distances >= 0.0))
        self.assertTrue(np.all(distances <= 0.10))

    def test_rotated_palm_uses_world_normal(self):
        s = math.sqrt(0.5)
        distances = self.sensor.measure(
            palm_position=[0.0, 0.0, 0.0],
            palm_quaternion=[0.0, 0.0, s, s],
            cube_center=[0.008, 0.12, 0.167],
            cube_quaternion=[0.0, 0.0, 0.0, 1.0],
            cube_half_extents=self.half,
        )
        self.assertAlmostEqual(float(distances[0]), 0.086, places=6)

    def test_miss_returns_max_distance(self):
        distances = self.sensor.measure(
            palm_position=[0.0, 0.0, 0.0],
            palm_quaternion=[0.0, 0.0, 0.0, 1.0],
            cube_center=[1.0, 1.0, 1.0],
            cube_quaternion=[0.0, 0.0, 0.0, 1.0],
            cube_half_extents=self.half,
        )
        np.testing.assert_allclose(distances, 0.10, atol=1e-7)

    def test_batch_output_shape(self):
        batch = self.sensor.measure_batch(
            palm_positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
            palm_quaternions=[[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]],
            cube_centers=[[0.12, 0.007, 0.167], [1.0, 1.0, 1.0]],
            cube_quaternions=[[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]],
            cube_half_extents=self.half,
        )
        self.assertEqual(batch.shape, (2, 24))
        self.assertAlmostEqual(float(batch[0, 0]), 0.086, places=6)
        np.testing.assert_allclose(batch[1], 0.10, atol=1e-7)

    def test_batch_supports_per_env_half_extents(self):
        half = np.array(
            [[0.02, 0.02, 0.02], [0.03, 0.03, 0.03]], dtype=float
        )
        batch = self.sensor.measure_batch(
            palm_positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
            palm_quaternions=[[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]],
            cube_centers=[[0.12, 0.007, 0.167], [0.12, 0.007, 0.167]],
            cube_quaternions=[[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]],
            cube_half_extents=half,
        )
        self.assertAlmostEqual(float(batch[0, 0] - batch[1, 0]), 0.01, places=6)


if __name__ == "__main__":
    unittest.main()