import unittest

import numpy as np

from grasp_rl.envs.termination import TerminationConfig, TerminationManager


class TerminationManagerTest(unittest.TestCase):
    def setUp(self):
        self.manager = TerminationManager(
            TerminationConfig(
                max_steps=240,
                pregrasp_angle_threshold_deg=30.0,
                pregrasp_distance_threshold=0.12,
                pregrasp_hold_steps=15,
                table_top_z=0.800,
                table_half_x=0.7,
                table_half_y=1.0,
            ),
            num_envs=2,
        )

    def update(
        self,
        step=1,
        z=0.825,
        x=0.0,
        y=0.0,
        collision=False,
        distance=0.05,
        angle_deg=10.0,
    ):
        alignment = float(np.cos(np.deg2rad(angle_deg)))
        return self.manager.update(
            step_counts=np.asarray([step, step], dtype=np.int64),
            cube_positions=np.asarray([[x, y, z], [x, y, z]], dtype=float),
            severe_collision=np.asarray([collision, collision], dtype=bool),
            pregrasp_distances=np.asarray([distance, distance], dtype=float),
            pregrasp_alignments=np.asarray([alignment, alignment], dtype=float),
        )

    def test_success_requires_15_consecutive_pregrasp_steps(self):
        for _ in range(14):
            report = self.update()
            self.assertFalse(report.success[0])
            self.assertFalse(report.dones[0])
        report = self.update()
        self.assertEqual(int(report.pregrasp_hold_steps[0]), 15)
        self.assertTrue(report.pregrasp_reached[0])
        self.assertTrue(report.success[0])
        self.assertTrue(report.dones[0])
        self.assertEqual(report.reasons[0], "success")

    def test_hold_resets_when_angle_or_distance_breaks(self):
        for _ in range(10):
            self.update()
        report = self.update(angle_deg=31.0)
        self.assertFalse(report.pregrasp_reached[0])
        self.assertEqual(int(report.pregrasp_hold_steps[0]), 0)
        self.assertFalse(report.success[0])

        for _ in range(10):
            self.update()
        report = self.update(distance=0.121)
        self.assertFalse(report.pregrasp_reached[0])
        self.assertEqual(int(report.pregrasp_hold_steps[0]), 0)

        for _ in range(14):
            report = self.update()
            self.assertFalse(report.success[0])
        report = self.update()
        self.assertTrue(report.success[0])

    def test_thresholds_are_checked(self):
        inside = self.update(angle_deg=29.0, distance=0.119)
        self.assertTrue(inside.pregrasp_reached[0])
        outside_angle = self.update(angle_deg=31.0, distance=0.05)
        self.assertFalse(outside_angle.pregrasp_reached[0])
        outside_distance = self.update(angle_deg=10.0, distance=0.121)
        self.assertFalse(outside_distance.pregrasp_reached[0])

    def test_drop_and_out_of_bounds_fail(self):
        report = self.update(z=0.79)
        self.assertTrue(report.dropped[0])
        self.assertTrue(report.failed[0])
        self.assertEqual(report.reasons[0], "dropped")
        report = self.update(x=0.8)
        self.assertTrue(report.out_of_bounds[0])
        self.assertTrue(report.failed[0])
        self.assertEqual(report.reasons[0], "out_of_bounds")

    def test_collision_blocks_success(self):
        for _ in range(15):
            report = self.update(collision=True)
        self.assertTrue(report.failed[0])
        self.assertFalse(report.success[0])
        self.assertEqual(report.reasons[0], "severe_collision")

    def test_timeout_is_truncation(self):
        report = self.update(step=239, distance=0.2)
        self.assertFalse(report.timeout[0])
        report = self.update(step=240, distance=0.2)
        self.assertTrue(report.timeout[0])
        self.assertTrue(report.truncated[0])
        self.assertTrue(report.dones[0])
        self.assertEqual(report.reasons[0], "timeout")

    def test_reset_clears_hold_steps(self):
        for _ in range(10):
            self.update()
        self.manager.reset([0])
        report = self.update()
        self.assertEqual(int(report.pregrasp_hold_steps[0]), 1)
        self.assertEqual(int(report.pregrasp_hold_steps[1]), 11)


    def make_grasp_manager(self):
        return TerminationManager(
            TerminationConfig(
                mode="grasp",
                max_steps=240,
                pregrasp_angle_threshold_deg=30.0,
                pregrasp_distance_threshold=0.12,
                pregrasp_hold_steps=15,
                grasp_lift_height=0.08,
                grasp_stable_steps=15,
                drop_detect_height=0.08,
                drop_fail_steps=9,
                initial_cube_z=0.827,
                table_top_z=0.800,
                table_half_x=0.7,
                table_half_y=1.0,
            ),
            num_envs=2,
        )

    @staticmethod
    def grasp_update(
        manager,
        step=1,
        z=0.91,
        x=0.0,
        y=0.0,
        collision=False,
        grasp=True,
        finger_contact_count=1,
        distance=0.05,
        angle_deg=10.0,
    ):
        alignment = float(np.cos(np.deg2rad(angle_deg)))
        return manager.update(
            step_counts=np.asarray([step, step], dtype=np.int64),
            cube_positions=np.asarray([[x, y, z], [x, y, z]], dtype=float),
            severe_collision=np.asarray([collision, collision], dtype=bool),
            pregrasp_distances=np.asarray([distance, distance], dtype=float),
            pregrasp_alignments=np.asarray([alignment, alignment], dtype=float),
            grasp_valid=np.asarray([grasp, grasp], dtype=bool),
            finger_contact_counts=np.full(2, finger_contact_count, dtype=np.int64),
        )

    def test_grasp_success_requires_lift_and_grasp(self):
        manager = self.make_grasp_manager()
        for _ in range(14):
            report = self.grasp_update(manager)
            self.assertFalse(report.success[0])
            self.assertFalse(report.dones[0])
        report = self.grasp_update(manager)
        self.assertEqual(int(report.grasp_hold_steps[0]), 15)
        self.assertTrue(report.success[0])
        self.assertTrue(report.dones[0])
        self.assertEqual(report.reasons[0], "success")

        manager = self.make_grasp_manager()
        for _ in range(20):
            self.assertFalse(self.grasp_update(manager, z=0.90).success[0])

        manager = self.make_grasp_manager()
        for _ in range(20):
            self.assertFalse(self.grasp_update(manager, grasp=False).success[0])

    def test_grasp_hold_resets_when_grasp_lost(self):
        manager = self.make_grasp_manager()
        for _ in range(10):
            self.grasp_update(manager)
        report = self.grasp_update(manager, grasp=False)
        self.assertEqual(int(report.grasp_hold_steps[0]), 0)
        self.assertFalse(report.stable[0])
        for _ in range(14):
            report = self.grasp_update(manager)
            self.assertFalse(report.success[0])
        report = self.grasp_update(manager)
        self.assertTrue(report.success[0])

    def test_drop_failure_requires_eight_centimeters_and_point_three_seconds(self):
        manager = self.make_grasp_manager()
        for _ in range(12):
            report = self.grasp_update(
                manager,
                z=0.897,
                grasp=False,
                finger_contact_count=0,
            )
            self.assertFalse(report.drop_failed[0])

        report = self.grasp_update(
            manager,
            z=0.907,
            grasp=True,
            finger_contact_count=1,
        )
        self.assertFalse(report.drop_failed[0])

        for _ in range(5):
            report = self.grasp_update(
                manager,
                z=0.907,
                grasp=False,
                finger_contact_count=0,
            )
            self.assertFalse(report.drop_failed[0])

        self.grasp_update(
            manager,
            z=0.907,
            grasp=True,
            finger_contact_count=1,
        )
        for _ in range(8):
            report = self.grasp_update(
                manager,
                z=0.907,
                grasp=False,
                finger_contact_count=0,
            )
            self.assertFalse(report.drop_failed[0])
            self.assertFalse(report.failed[0])

        report = self.grasp_update(
            manager,
            z=0.907,
            grasp=False,
            finger_contact_count=0,
        )
        self.assertTrue(report.drop_failed[0])
        self.assertTrue(report.failed[0])
        self.assertTrue(report.dones[0])
        self.assertFalse(report.success[0])
        self.assertEqual(report.reasons[0], "drop_failed")

    def test_grasp_mode_requires_grasp_input(self):
        manager = self.make_grasp_manager()
        with self.assertRaises(ValueError):
            manager.update(
                step_counts=np.asarray([1, 1], dtype=np.int64),
                cube_positions=np.asarray([[0.0, 0.0, 0.885], [0.0, 0.0, 0.885]], dtype=float),
                severe_collision=np.zeros(2, dtype=bool),
                pregrasp_distances=np.full(2, 0.05),
                pregrasp_alignments=np.ones(2),
            )
    def test_grasp_thresholds_use_per_env_initial_cube_z(self):
        manager = self.make_grasp_manager()
        report = manager.update(
            step_counts=np.asarray([1, 1], dtype=np.int64),
            cube_positions=np.asarray(
                [[0.0, 0.0, 0.908], [0.0, 0.0, 0.908]], dtype=float
            ),
            severe_collision=np.zeros(2, dtype=bool),
            pregrasp_distances=np.full(2, 0.05),
            pregrasp_alignments=np.ones(2),
            grasp_valid=np.ones(2, dtype=bool),
            finger_contact_counts=np.ones(2, dtype=np.int64),
            initial_cube_z=np.asarray([0.827, 0.829], dtype=float),
        )
        np.testing.assert_array_equal(report.stable, [True, False])
        np.testing.assert_array_equal(report.grasp_hold_steps, [1, 0])


if __name__ == "__main__":
    unittest.main()