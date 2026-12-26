import unittest
from grasp_rl import specs


class SpecsTest(unittest.TestCase):
    def test_default_action_order_freezes_lab_wrist_module(self):
        self.assertEqual(specs.FULL_ACTION_DIM, 13)
        self.assertEqual(specs.DEFAULT_FROZEN_JOINTS, ("joint17", "joint18", "joint19"))
        self.assertEqual(specs.ACTION_DIM, 10)
        self.assertEqual(
            list(specs.ACTION_JOINTS),
            [
                "shoulder_pan_joint",
                "shoulder_lift_joint",
                "elbow_joint",
                "wrist_1_joint",
                "wrist_2_joint",
                "wrist_3_joint",
                "joint4",
                "joint3",
                "joint14",
                "joint13",
            ],
        )

    def test_action_modes_can_be_switched(self):
        self.assertEqual(specs.resolve_action_joints(()), specs.FULL_ACTION_JOINTS)
        self.assertEqual(
            specs.resolve_action_joints(specs.UR5_WRIST_JOINTS),
            (
                "shoulder_pan_joint",
                "shoulder_lift_joint",
                "elbow_joint",
                "joint17",
                "joint18",
                "joint19",
                "joint4",
                "joint3",
                "joint14",
                "joint13",
            ),
        )
        with self.assertRaises(ValueError):
            specs.resolve_action_joints(("unknown_joint",))

    def test_observation_layout_is_138_dim_and_contiguous(self):
        expected = [
            ("joint_positions", 10),
            ("joint_velocities", 10),
            ("hand_object_relative_pose", 7),
            ("cube_world_pose", 7),
            ("cube_twist", 6),
            ("previous_action", 10),
            ("palm_proximity", 24),
            ("vision_latent", 64),
        ]
        self.assertEqual(specs.OBSERVATION_GROUPS, tuple(expected))
        self.assertEqual(sum(dim for _, dim in specs.OBSERVATION_GROUPS), specs.OBSERVATION_DIM)
        self.assertEqual(specs.OBSERVATION_DIM, 138)
        offset = 0
        for name, dim in specs.OBSERVATION_GROUPS:
            self.assertEqual(specs.OBSERVATION_OFFSETS[name], offset)
            offset += dim

    def test_full_action_mode_observation_layout_is_147_dim(self):
        groups, offsets, dim = specs.observation_layout(13)
        self.assertEqual(dim, 147)
        self.assertEqual(dict(groups)["previous_action"], 13)
        self.assertEqual(offsets["vision_latent"], 83)

    def test_control_timing(self):
        self.assertAlmostEqual(specs.SIM_DT, 1.0 / 60.0)
        self.assertEqual(specs.ACTION_REPEAT, 2)
        self.assertAlmostEqual(specs.CONTROL_DT, 1.0 / 30.0)
        self.assertEqual(specs.MAX_EPISODE_STEPS, 240)

    def test_explicit_coupling_map(self):
        expected = {
            "joint1": "joint3",
            "joint5": "joint3",
            "joint9": "joint3",
            "joint2": "joint3",
            "joint6": "joint3",
            "joint10": "joint3",
            "joint7": "joint3",
            "joint11": "joint3",
            "joint8": "joint4",
            "joint12": "joint4",
            "joint15": "joint14",
            "joint16": "joint14",
        }
        self.assertEqual(dict(specs.PASSIVE_JOINT_MASTERS), expected)


if __name__ == "__main__":
    unittest.main()