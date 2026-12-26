import unittest
import numpy as np
from grasp_rl.normalization import (
    normalize_joint_positions,
    normalize_joint_velocities,
    normalize_proximity_distances,
)


class NormalizationTest(unittest.TestCase):
    def test_joint_positions_use_limits_and_clip(self):
        q = np.array([0.0, 1.0, 2.0, 2.5], dtype=float)
        out = normalize_joint_positions(q, [0.0, 0.0, 0.0, 0.0], [2.0, 2.0, 2.0, 2.0])
        np.testing.assert_allclose(out, [-1.0, 0.0, 1.0, 1.0], atol=1e-7)

    def test_joint_velocities_scale_and_clip(self):
        out = normalize_joint_velocities([0.0, 1.5, -2.0, 4.0], [1.0, 3.0, 3.0, 3.0])
        np.testing.assert_allclose(out, [0.0, 0.5, -2.0 / 3.0, 1.0], atol=1e-7)

    def test_proximity_distances_scale_and_clip(self):
        out = normalize_proximity_distances([0.0, 0.05, 0.1, 0.2], max_distance=0.1)
        np.testing.assert_allclose(out, [0.0, 0.5, 1.0, 1.0], atol=1e-7)

    def test_rejects_invalid_shapes(self):
        with self.assertRaises(ValueError):
            normalize_joint_positions([0.0], [0.0, 0.0], [1.0, 1.0])
        with self.assertRaises(ValueError):
            normalize_joint_velocities([0.0], [0.0])


if __name__ == "__main__":
    unittest.main()