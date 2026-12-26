import math
import unittest
import numpy as np
from grasp_rl.geometry import (
    palm_box_alignment_and_distance,
    point_to_box_surface_distance,
    ray_aabb_distance,
)


class GeometryTest(unittest.TestCase):
    def test_point_to_box_surface_distance_outside_face(self):
        d = point_to_box_surface_distance([0.125, 0.0, 0.0], [0.0, 0.0, 0.0], [0.025, 0.025, 0.025])
        self.assertAlmostEqual(d, 0.1, places=7)

    def test_point_to_box_surface_distance_inside_and_corner(self):
        half = np.array([0.025, 0.025, 0.025])
        self.assertEqual(point_to_box_surface_distance([0.0, 0.0, 0.0], [0.0, 0.0, 0.0], half), 0.0)
        d = point_to_box_surface_distance([0.125, 0.125, 0.125], [0.0, 0.0, 0.0], half)
        self.assertAlmostEqual(d, math.sqrt(3.0) * 0.1, places=7)

    def test_point_to_box_surface_distance_with_rotation(self):
        rot = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        point = rot @ np.array([0.125, 0.0, 0.0])
        d = point_to_box_surface_distance(point, [0.0, 0.0, 0.0], [0.025, 0.025, 0.025], rot)
        self.assertAlmostEqual(d, 0.1, places=7)

    def test_ray_aabb_distance_hit_miss_and_inside(self):
        center = np.array([0.0, 0.0, 0.0])
        half = np.array([0.025, 0.025, 0.025])
        self.assertAlmostEqual(
            ray_aabb_distance([0.0, 0.0, 0.2], [0.0, 0.0, -1.0], center, half, 0.5),
            0.175,
            places=7,
        )
        self.assertAlmostEqual(
            ray_aabb_distance([0.0, 0.2, 0.2], [0.0, 0.0, -1.0], center, half, 0.5),
            0.5,
            places=7,
        )
        self.assertEqual(
            ray_aabb_distance([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], center, half, 0.5),
            0.0,
        )


    def test_palm_box_alignment_and_distance_batch(self):
        normal_down = [0.0, 0.0, -1.0]
        distance, alignment = palm_box_alignment_and_distance(
            palm_positions=[[0.0, 0.0, 0.225], [0.0, 0.0, 0.225]],
            palm_normals=[normal_down, [1.0, 0.0, 0.0]],
            cube_positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
            cube_quaternions=[[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]],
            cube_half_extents=[0.025, 0.025, 0.025],
        )
        np.testing.assert_allclose(distance, [0.2, 0.2], atol=1e-7)
        np.testing.assert_allclose(alignment, [1.0, 0.0], atol=1e-7)

    def test_palm_box_alignment_and_distance_uses_per_env_half_extents(self):
        distance, _ = palm_box_alignment_and_distance(
            palm_positions=[[0.0, 0.0, 0.225], [0.0, 0.0, 0.225]],
            palm_normals=[[0.0, 0.0, -1.0], [0.0, 0.0, -1.0]],
            cube_positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
            cube_quaternions=[[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]],
            cube_half_extents=[[0.02, 0.02, 0.02], [0.03, 0.03, 0.03]],
        )
        np.testing.assert_allclose(distance, [0.205, 0.195], atol=1e-7)
if __name__ == "__main__":
    unittest.main()