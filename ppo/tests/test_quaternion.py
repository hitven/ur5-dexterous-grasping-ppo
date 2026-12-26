import unittest
import numpy as np
from grasp_rl.quaternion import (
    canonical_quaternion,
    normalize_quaternion,
    quat_xyzw_to_matrix,
    quat_multiply,
    relative_quaternion,
    rotate_vector,
)


class QuaternionTest(unittest.TestCase):
    def test_normalize(self):
        q = normalize_quaternion([0.0, 0.0, 0.0, 2.0])
        np.testing.assert_allclose(q, [0.0, 0.0, 0.0, 1.0], atol=1e-8)

    def test_canonical_sign(self):
        q1 = [0.1, -0.2, 0.3, -0.9]
        q2 = [-0.1, 0.2, -0.3, 0.9]
        np.testing.assert_allclose(canonical_quaternion(q1), canonical_quaternion(q2), atol=1e-8)
        self.assertGreaterEqual(canonical_quaternion(q1)[3], 0.0)
        np.testing.assert_allclose(canonical_quaternion([-1.0, 0.0, 0.0, 0.0]), [1.0, 0.0, 0.0, 0.0])

    def test_rotate_z_90_degrees(self):
        s = np.sqrt(0.5)
        q = [0.0, 0.0, s, s]
        np.testing.assert_allclose(rotate_vector(q, [1.0, 0.0, 0.0]), [0.0, 1.0, 0.0], atol=1e-7)

    def test_relative_quaternion(self):
        s = np.sqrt(0.5)
        q_obj = [0.0, 0.0, s, s]
        q_hand = [0.0, 0.0, 1.0, 0.0]
        q_rel = relative_quaternion(q_obj, q_hand)
        np.testing.assert_allclose(quat_xyzw_to_matrix(q_rel), quat_xyzw_to_matrix([0.0, 0.0, s, s]), atol=1e-7)

    def test_quat_multiply_identity(self):
        q = [0.1, 0.2, 0.3, 0.4]
        np.testing.assert_allclose(quat_multiply([0.0, 0.0, 0.0, 1.0], q), q, atol=1e-8)


if __name__ == "__main__":
    unittest.main()