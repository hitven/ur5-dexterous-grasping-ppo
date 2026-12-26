import math
import unittest

import numpy as np

from grasp_rl import specs
from grasp_rl.envs.observation_builder import ObservationBuilder, ObservationInputs


class ObservationBuilderTest(unittest.TestCase):
    def setUp(self):
        self.builder = ObservationBuilder(
            joint_lower=-np.ones(specs.ACTION_DIM),
            joint_upper=np.ones(specs.ACTION_DIM),
            joint_velocity_limits=np.ones(specs.ACTION_DIM),
            proximity_max_distance=0.10,
        )

    @staticmethod
    def make_state(**overrides):
        values = dict(
            joint_positions=np.zeros(specs.ACTION_DIM),
            joint_velocities=np.zeros(specs.ACTION_DIM),
            palm_position_world=np.array([0.0, 0.0, 1.0]),
            palm_quaternion_xyzw=np.array([0.0, 0.0, 0.0, 1.0]),
            cube_position_world=np.array([0.0, 0.0, 0.0]),
            cube_quaternion_xyzw=np.array([0.0, 0.0, 0.0, 1.0]),
            cube_linear_velocity=np.array([0.1, 0.2, 0.3]),
            cube_angular_velocity=np.array([0.4, 0.5, 0.6]),
            previous_action=np.zeros(specs.ACTION_DIM),
            palm_proximity_distances=np.zeros(24),
            vision_latent=None,
        )
        values.update(overrides)
        return ObservationInputs(**values)

    def group(self, obs, name):
        dims = dict(self.builder.observation_groups)
        start = self.builder.observation_offsets[name]
        return obs[start:start + dims[name]]

    def test_fixed_138_layout_and_scaling(self):
        proximity = np.arange(24, dtype=float) * 0.01
        state = self.make_state(
            joint_positions=np.full(10, 0.5),
            joint_velocities=np.full(10, 0.25),
            previous_action=np.arange(10, dtype=float) / 9.0,
            palm_proximity_distances=proximity,
        )
        obs = self.builder.build(state)
        self.assertEqual(obs.shape, (138,))
        self.assertEqual(obs.dtype, np.float32)
        np.testing.assert_allclose(self.group(obs, "joint_positions"), 0.5, atol=1e-6)
        np.testing.assert_allclose(self.group(obs, "joint_velocities"), 0.25, atol=1e-6)
        np.testing.assert_allclose(
            self.group(obs, "hand_object_relative_pose"),
            [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            atol=1e-6,
        )
        np.testing.assert_allclose(self.group(obs, "cube_world_pose"), [0, 0, 0, 0, 0, 0, 1], atol=1e-6)
        np.testing.assert_allclose(self.group(obs, "cube_twist"), [0.1, 0.2, 0.3, 0.4, 0.5, 0.6], atol=1e-6)
        np.testing.assert_allclose(self.group(obs, "previous_action"), np.arange(10) / 9.0, atol=1e-6)
        np.testing.assert_allclose(
            self.group(obs, "palm_proximity"),
            np.clip(proximity / 0.10, 0.0, 1.0),
            atol=1e-6,
        )
        np.testing.assert_allclose(self.group(obs, "vision_latent"), np.zeros(64), atol=1e-6)

    def test_full_action_builder_supports_147_layout(self):
        builder = ObservationBuilder(
            joint_lower=-np.ones(13),
            joint_upper=np.ones(13),
            joint_velocity_limits=np.ones(13),
            proximity_max_distance=0.10,
        )
        obs = builder.build(
            self.make_state(
                joint_positions=np.zeros(13),
                joint_velocities=np.zeros(13),
                previous_action=np.ones(13),
            )
        )
        self.assertEqual(obs.shape, (147,))
        self.assertEqual(builder.observation_dim, 147)
        previous = obs[
            builder.observation_offsets["previous_action"] :
            builder.observation_offsets["previous_action"] + 13
        ]
        np.testing.assert_allclose(previous, 1.0)

    def test_relative_pose_is_expressed_in_cube_frame(self):
        s = math.sqrt(0.5)
        q_cube = np.array([0.0, 0.0, s, s])
        state = self.make_state(
            cube_position_world=np.array([1.0, 0.0, 0.0]),
            cube_quaternion_xyzw=q_cube,
            palm_position_world=np.array([1.0, 1.0, 0.0]),
            palm_quaternion_xyzw=np.array([0.0, 0.0, 0.0, 1.0]),
        )
        obs = self.builder.build(state)
        relative = self.group(obs, "hand_object_relative_pose")
        np.testing.assert_allclose(relative[:3], [1.0, 0.0, 0.0], atol=1e-6)
        np.testing.assert_allclose(relative[3:], [0.0, 0.0, -s, s], atol=1e-6)

    def test_negative_quaternions_are_canonicalized(self):
        state = self.make_state(
            cube_quaternion_xyzw=np.array([0.0, 0.0, 0.0, -1.0]),
            palm_quaternion_xyzw=np.array([0.0, 0.0, 0.0, -1.0]),
        )
        obs = self.builder.build(state)
        np.testing.assert_allclose(self.group(obs, "cube_world_pose")[3:], [0.0, 0.0, 0.0, 1.0], atol=1e-6)
        np.testing.assert_allclose(self.group(obs, "hand_object_relative_pose")[3:], [0.0, 0.0, 0.0, 1.0], atol=1e-6)

    def test_custom_vision_latent_and_previous_action_clip(self):
        latent = np.linspace(-1.0, 1.0, 64)
        state = self.make_state(
            previous_action=np.array([2.0] + [0.0] * 8 + [-2.0]),
            vision_latent=latent,
        )
        obs = self.builder.build(state)
        np.testing.assert_allclose(self.group(obs, "previous_action")[0], 1.0)
        np.testing.assert_allclose(self.group(obs, "previous_action")[-1], -1.0)
        np.testing.assert_allclose(self.group(obs, "vision_latent"), latent, atol=1e-6)

    def test_rejects_invalid_input_shapes(self):
        with self.assertRaises(ValueError):
            self.builder.build(self.make_state(joint_positions=np.zeros(9)))
        with self.assertRaises(ValueError):
            self.builder.build(self.make_state(previous_action=np.zeros(9)))
        with self.assertRaises(ValueError):
            self.builder.build(self.make_state(palm_proximity_distances=np.zeros(23)))
        with self.assertRaises(ValueError):
            self.builder.build(self.make_state(vision_latent=np.zeros(63)))


if __name__ == "__main__":
    unittest.main()