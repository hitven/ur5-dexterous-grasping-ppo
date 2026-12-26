import unittest

import numpy as np

from grasp_rl.envs.contact_monitor import ContactMonitor


class ContactMonitorTest(unittest.TestCase):
    def setUp(self):
        self.monitor = ContactMonitor(
            num_envs=2,
            finger_body_indices={
                "little": 2,
                "ring": 3,
                "middle": 4,
                "index": 5,
                "thumb": 6,
            },
            hand_body_indices=[2, 3, 4, 5, 6],
            arm_body_indices=[7, 8],
            cube_body_index=1,
            table_body_index=0,
            finger_force_threshold=0.5,
            hand_table_force_threshold=10.0,
            arm_table_force_threshold=50.0,
            arm_cube_force_threshold=20.0,
            sustain_steps=3,
        )

    def test_empty_contact_inputs(self):
        report = self.monitor.update([], [], [], [])
        self.assertEqual(report.finger_forces.shape, (2, 5))
        self.assertEqual(report.valid_finger_count.tolist(), [0, 0])
        self.assertEqual(report.grasp_valid.tolist(), [False, False])
        self.assertEqual(report.severe_collision.tolist(), [False, False])

    def test_finger_cube_contacts_and_grasp_validity(self):
        # Env 0 has little finger only. Env 1 has little + thumb, which is valid.
        report = self.monitor.update(
            env_indices=[0, 1, 1],
            local_body_a=[2, 2, 6],
            local_body_b=[1, 1, 1],
            normal_forces=[0.6, 0.7, 0.6],
        )
        self.assertAlmostEqual(float(report.finger_forces[0, 0]), 0.6)
        self.assertAlmostEqual(float(report.finger_forces[1, 0]), 0.7)
        self.assertAlmostEqual(float(report.finger_forces[1, 4]), 0.6)
        self.assertEqual(report.valid_finger_count.tolist(), [1, 2])
        self.assertEqual(report.grasp_valid.tolist(), [False, True])

        # Two non-thumb fingers alone do not satisfy thumb + opposing finger.
        report = self.monitor.update(
            env_indices=[1, 1],
            local_body_a=[2, 3],
            local_body_b=[1, 1],
            normal_forces=[0.6, 0.6],
        )
        self.assertEqual(report.valid_finger_count.tolist(), [0, 2])
        self.assertEqual(report.grasp_valid.tolist(), [False, False])

        # Thumb alone is also not a valid grasp.
        report = self.monitor.update(
            env_indices=[1],
            local_body_a=[6],
            local_body_b=[1],
            normal_forces=[0.6],
        )
        self.assertEqual(report.grasp_valid.tolist(), [False, False])

    def test_multiple_contacts_on_one_finger_accumulate(self):
        report = self.monitor.update(
            env_indices=[0, 0],
            local_body_a=[2, 2],
            local_body_b=[1, 1],
            normal_forces=[0.3, -0.3],
        )
        self.assertAlmostEqual(float(report.finger_forces[0, 0]), 0.6)
        self.assertTrue(report.finger_contacts[0, 0])

    def test_contact_pair_order_is_symmetric(self):
        report = self.monitor.update(
            env_indices=[0, 0],
            local_body_a=[1, 0],
            local_body_b=[2, 3],
            normal_forces=[0.6, 12.0],
        )
        self.assertTrue(report.finger_contacts[0, 0])
        self.assertGreater(float(report.hand_table_forces[0]), 0.0)
        self.assertFalse(report.hand_table_collision[0])

    def test_persistent_hand_table_collision_and_reset(self):
        args = dict(env_indices=[0, 0], local_body_a=[2, 0], local_body_b=[0, 2], normal_forces=[12.0, 12.0])
        self.assertFalse(self.monitor.update(**args).hand_table_collision[0])
        self.assertFalse(self.monitor.update(**args).hand_table_collision[0])
        self.assertTrue(self.monitor.update(**args).hand_table_collision[0])
        reset_report = self.monitor.update(env_indices=[], local_body_a=[], local_body_b=[], normal_forces=[], reset_mask=[True, False])
        self.assertFalse(reset_report.hand_table_collision[0])
        self.assertFalse(self.monitor.update(**args).hand_table_collision[0])

    def test_arm_table_and_arm_cube_thresholds(self):
        for _ in range(3):
            report = self.monitor.update(
                env_indices=[0, 1],
                local_body_a=[7, 8],
                local_body_b=[0, 1],
                normal_forces=[50.0, 20.0],
            )
        self.assertTrue(report.arm_table_collision[0])
        self.assertTrue(report.arm_cube_collision[1])
        self.assertTrue(report.severe_collision[0])
        self.assertTrue(report.severe_collision[1])

    def test_cube_table_contact_is_ignored(self):
        for _ in range(4):
            report = self.monitor.update(
                env_indices=[0],
                local_body_a=[1],
                local_body_b=[0],
                normal_forces=[100.0],
            )
        self.assertFalse(report.severe_collision[0])

    def test_rejects_mismatched_contact_arrays(self):
        with self.assertRaises(ValueError):
            self.monitor.update([0], [1, 2], [0], [10.0])


if __name__ == "__main__":
    unittest.main()