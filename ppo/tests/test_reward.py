import unittest

import numpy as np

from grasp_rl.envs.reward import RewardConfig, RewardFunction, RewardInputs


class RewardFunctionTest(unittest.TestCase):
    def setUp(self):
        self.reward = RewardFunction(
            RewardConfig(),
            num_envs=1,
            cube_half_extents=np.array([0.025, 0.025, 0.025]),
        )

    @staticmethod
    def state(
        normal,
        palm_z=0.425,
        cube_z=0.0,
        action=None,
        previous_action=None,
        **extra,
    ):
        return RewardInputs(
            palm_position_world=np.array([[0.0, 0.0, palm_z]], dtype=float),
            palm_normal_world=np.array([normal], dtype=float),
            cube_position_world=np.array([[0.0, 0.0, cube_z]], dtype=float),
            cube_quaternion_xyzw=np.array([[0.0, 0.0, 0.0, 1.0]], dtype=float),
            action=np.zeros((1, 10), dtype=float)
            if action is None
            else np.asarray(action, dtype=float),
            previous_action=np.zeros((1, 10), dtype=float)
            if previous_action is None
            else np.asarray(previous_action, dtype=float),
            **extra,
        )

    def update(self, state, severe_collision=False):
        return self.reward.update(
            state, np.asarray([severe_collision], dtype=bool)
        )

    def test_approach_potential_rewards_gain_and_penalizes_retreat(self):
        r_far = self.update(self.state([0.0, 0.0, -1.0], palm_z=0.425))
        self.assertAlmostEqual(float(r_far.terms["approach"][0]), 0.0, places=6)

        r_close = self.update(self.state([0.0, 0.0, -1.0], palm_z=0.225))
        self.assertAlmostEqual(float(r_close.terms["approach"][0]), 2.0, places=5)

        r_back = self.update(self.state([0.0, 0.0, -1.0], palm_z=0.425))
        self.assertAlmostEqual(float(r_back.terms["approach"][0]), -2.0, places=5)

    def test_full_angle_gate_rewards_misaligned_improvement(self):
        self.update(self.state([1.0, 0.0, 0.0], palm_z=0.425))
        r_close = self.update(self.state([1.0, 0.0, 0.0], palm_z=0.225))
        self.assertAlmostEqual(float(r_close.terms["approach"][0]), 1.0, places=5)

        r_align = self.update(self.state([0.0, 0.0, -1.0], palm_z=0.225))
        self.assertAlmostEqual(float(r_align.terms["approach"][0]), 1.0, places=5)

    def test_opposite_alignment_has_zero_gate(self):
        self.update(self.state([0.0, 0.0, 1.0], palm_z=0.425))
        r_close = self.update(self.state([0.0, 0.0, 1.0], palm_z=0.225))
        self.assertAlmostEqual(float(r_close.terms["approach"][0]), 0.0, places=6)

    def test_partial_alignment_uses_normalized_cosine_gate(self):
        normal_15 = [
            float(np.sin(np.deg2rad(15.0))),
            0.0,
            float(-np.cos(np.deg2rad(15.0))),
        ]
        self.update(self.state(normal_15, palm_z=0.225))
        r = self.update(self.state(normal_15, palm_z=0.125))
        expected_gate = 0.5 * (np.cos(np.deg2rad(15.0)) + 1.0)
        self.assertAlmostEqual(
            float(r.terms["approach"][0]), expected_gate, places=5
        )

    def test_depth_floor_stops_reward_inside_cube(self):
        self.update(self.state([0.0, 0.0, -1.0], palm_z=0.425))
        r_surface = self.update(self.state([0.0, 0.0, -1.0], palm_z=0.025))
        self.assertAlmostEqual(float(r_surface.terms["approach"][0]), 3.9, places=5)

        r_inside = self.update(self.state([0.0, 0.0, -1.0], palm_z=0.0))
        self.assertAlmostEqual(float(r_inside.terms["approach"][0]), 0.0, places=6)

    def test_only_stage0_terms_are_reported(self):
        action = np.ones((1, 10), dtype=float)
        previous_action = np.zeros((1, 10), dtype=float)
        r = self.update(
            self.state(
                [0.0, 0.0, 1.0],
                palm_z=0.425,
                action=action,
                previous_action=previous_action,
            ),
            severe_collision=True,
        )
        self.assertEqual(
            set(r.terms),
            {"approach", "smooth_penalty", "collision_penalty"},
        )
        self.assertAlmostEqual(float(r.terms["smooth_penalty"][0]), -0.01, places=7)
        self.assertAlmostEqual(float(r.terms["collision_penalty"][0]), -2.0, places=7)
        self.assertAlmostEqual(float(r.rewards[0]), -2.01, places=6)

    def test_batch_histories_are_independent_and_reset_clears_baseline(self):
        reward = RewardFunction(
            RewardConfig(),
            num_envs=2,
            cube_half_extents=np.array([0.025, 0.025, 0.025]),
        )

        def batch_state(z0, z1):
            return RewardInputs(
                palm_position_world=np.array(
                    [[0.0, 0.0, z0], [0.0, 0.0, z1]], dtype=float
                ),
                palm_normal_world=np.array(
                    [[0.0, 0.0, -1.0], [0.0, 0.0, -1.0]], dtype=float
                ),
                cube_position_world=np.zeros((2, 3), dtype=float),
                cube_quaternion_xyzw=np.array(
                    [[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]], dtype=float
                ),
                action=np.zeros((2, 10), dtype=float),
                previous_action=np.zeros((2, 10), dtype=float),
            )

        none = np.zeros(2, dtype=bool)
        reward.update(batch_state(0.425, 0.425), none)
        r_move = reward.update(batch_state(0.225, 0.425), none)
        np.testing.assert_allclose(r_move.terms["approach"], [2.0, 0.0], atol=1e-5)

        reward.reset([0])
        r_reset = reward.update(batch_state(0.225, 0.425), none)
        np.testing.assert_allclose(r_reset.terms["approach"], [0.0, 0.0], atol=1e-5)

    def make_stage1_reward(
        self,
        action_dim=10,
        overlift_penalty_weight=0.0,
        linear_velocity_penalty_weight=0.0,
        angular_velocity_penalty_weight=0.0,
        tool0_linear_velocity_penalty_weight=0.0,
        tool0_angular_velocity_penalty_weight=0.0,
        drop_penalty_weight=0.0,
    ):
        config = RewardConfig(
            approach_weight=6.0,
            smooth_weight=0.003,
            collision_penalty=5.0,
            finger_closure_weight=1.0,
            closure_max_angle_deg=30.0,
            closure_max_distance=0.05,
            closure_target=0.5,
            contact_weight=0.0,
            grasp_weight=1.0,
            grasp_decay=0.9,
            grasp_table_fraction=0.2,
            grasp_lift_threshold=0.01,
            lift_weight=15.0,
            lift_height=0.08,
            lift_milestone_bonus=3.0,
            linear_velocity_penalty_weight=linear_velocity_penalty_weight,
            angular_velocity_penalty_weight=angular_velocity_penalty_weight,
            linear_velocity_scale=0.6,
            angular_velocity_scale=10.0,
            tool0_linear_velocity_penalty_weight=tool0_linear_velocity_penalty_weight,
            tool0_angular_velocity_penalty_weight=tool0_angular_velocity_penalty_weight,
            tool0_linear_velocity_scale=0.8,
            tool0_angular_velocity_scale=6.0,
            hold_weight=0.5,
            success_bonus=30.0,
            overlift_penalty_weight=overlift_penalty_weight,
            overlift_height=0.35,
            overlift_span=0.10,
            drop_penalty_weight=drop_penalty_weight,
        )
        return RewardFunction(
            config,
            num_envs=1,
            cube_half_extents=np.array([0.025, 0.025, 0.025]),
            action_dim=action_dim,
            initial_cube_z=0.0,
        )

    def test_stage1_closure_reward_uses_gate_and_baseline(self):
        reward = self.make_stage1_reward()
        base = dict(
            finger_contacts=np.zeros((1, 5), dtype=bool),
            grasp_valid=np.zeros(1, dtype=bool),
            stable=np.zeros(1, dtype=bool),
            success=np.zeros(1, dtype=bool),
        )
        r_enter = reward.update(
            self.state([0.0, 0.0, -1.0], palm_z=0.07, finger_closure=np.array([0.2]), **base),
            np.zeros(1, dtype=bool),
        )
        self.assertAlmostEqual(float(r_enter.terms["finger_closure"][0]), 0.0, places=6)

        r_close = reward.update(
            self.state([0.0, 0.0, -1.0], palm_z=0.07, finger_closure=np.array([0.4]), **base),
            np.zeros(1, dtype=bool),
        )
        self.assertAlmostEqual(float(r_close.terms["finger_closure"][0]), 0.4, places=6)

        r_open = reward.update(
            self.state([0.0, 0.0, -1.0], palm_z=0.07, finger_closure=np.array([0.3]), **base),
            np.zeros(1, dtype=bool),
        )
        self.assertAlmostEqual(float(r_open.terms["finger_closure"][0]), -0.2, places=6)

        r_boundary = reward.update(
            self.state([0.0, 0.0, -1.0], palm_z=0.075, finger_closure=np.array([0.9]), **base),
            np.zeros(1, dtype=bool),
        )
        self.assertAlmostEqual(float(r_boundary.terms["finger_closure"][0]), 0.0, places=6)

        r_far = reward.update(
            self.state([0.0, 0.0, -1.0], palm_z=0.425, finger_closure=np.array([0.9]), **base),
            np.zeros(1, dtype=bool),
        )
        self.assertAlmostEqual(float(r_far.terms["finger_closure"][0]), 0.0, places=6)

        r_reenter = reward.update(
            self.state([0.0, 0.0, -1.0], palm_z=0.07, finger_closure=np.array([0.9]), **base),
            np.zeros(1, dtype=bool),
        )
        self.assertAlmostEqual(float(r_reenter.terms["finger_closure"][0]), 0.0, places=6)

    def make_fingertip_reward(self):
        config = RewardConfig(
            smooth_weight=0.003,
            closure_max_angle_deg=30.0,
            closure_max_distance=0.05,
            fingertip_distance_weight=4.0,
            fingertip_max_distance=0.12,
            fingertip_min_distance=0.005,
        )
        return RewardFunction(
            config,
            num_envs=1,
            cube_half_extents=np.array([0.025, 0.025, 0.025]),
            action_dim=10,
            initial_cube_z=0.0,
            thumb_finger_index=4,
            index_finger_index=3,
        )

    def test_fingertip_distance_uses_palm_gate_and_baseline(self):
        reward = self.make_fingertip_reward()
        pads = np.tile(np.array([0.0, 0.0, 0.10]), (1, 5, 1))

        r_outside = reward.update(
            self.state([0.0, 0.0, -1.0], palm_z=0.425, fingertip_pad_positions=pads),
            np.zeros(1, dtype=bool),
        )
        self.assertAlmostEqual(float(r_outside.terms["fingertip_distance"][0]), 0.0, places=6)

        r_enter = reward.update(
            self.state([0.0, 0.0, -1.0], palm_z=0.07, fingertip_pad_positions=pads),
            np.zeros(1, dtype=bool),
        )
        self.assertAlmostEqual(float(r_enter.terms["fingertip_distance"][0]), 0.0, places=6)

        pads[0, 3] = np.array([0.0, 0.0, 0.035])
        pads[0, 4] = np.array([0.0, 0.0, 0.030])
        r_approach = reward.update(
            self.state([0.0, 0.0, -1.0], palm_z=0.07, fingertip_pad_positions=pads),
            np.zeros(1, dtype=bool),
        )
        base_close = 1.0 - 0.075 / 0.12
        thumb_close = 1.0 - 0.005 / 0.12
        index_close = 1.0 - 0.010 / 0.12
        expected = 4.0 * (
            0.5 * thumb_close + 0.25 * index_close + 0.25 * base_close - base_close
        )
        self.assertAlmostEqual(
            float(r_approach.terms["fingertip_distance"][0]), expected, places=6
        )

        r_angle_out = reward.update(
            self.state(
                [0.70710678, 0.0, -0.70710678],
                palm_z=0.07,
                fingertip_pad_positions=pads,
            ),
            np.zeros(1, dtype=bool),
        )
        self.assertAlmostEqual(float(r_angle_out.terms["fingertip_distance"][0]), 0.0, places=6)

    def test_fingertip_distance_uses_explicit_index_and_remaining_finger(self):
        reward = self.make_fingertip_reward()
        pads = np.tile(np.array([0.0, 0.0, 0.10]), (1, 5, 1))
        reward.update(
            self.state([0.0, 0.0, -1.0], palm_z=0.07, fingertip_pad_positions=pads),
            np.zeros(1, dtype=bool),
        )

        pads[0, 3] = np.array([0.0, 0.0, 0.030])
        r_best = reward.update(
            self.state([0.0, 0.0, -1.0], palm_z=0.07, fingertip_pad_positions=pads),
            np.zeros(1, dtype=bool),
        )
        base_close = 1.0 - 0.075 / 0.12
        index_close = 1.0 - 0.005 / 0.12
        expected = 4.0 * 0.25 * (index_close - base_close)
        self.assertAlmostEqual(
            float(r_best.terms["fingertip_distance"][0]), expected, places=6
        )

        reward.reset([0])
        pads = np.tile(np.array([0.0, 0.0, 0.10]), (1, 5, 1))
        reward.update(
            self.state([0.0, 0.0, -1.0], palm_z=0.07, fingertip_pad_positions=pads),
            np.zeros(1, dtype=bool),
        )
        pads[0, 2] = np.array([0.0, 0.0, 0.030])
        r_remaining = reward.update(
            self.state([0.0, 0.0, -1.0], palm_z=0.07, fingertip_pad_positions=pads),
            np.zeros(1, dtype=bool),
        )
        remaining_close = 1.0 - 0.005 / 0.12
        expected_remaining = 4.0 * 0.25 * (remaining_close - base_close)
        self.assertAlmostEqual(
            float(r_remaining.terms["fingertip_distance"][0]),
            expected_remaining,
            places=6,
        )

    def test_fingertip_distance_minimum_distance_prevents_farming(self):
        reward = self.make_fingertip_reward()
        pads = np.tile(np.array([0.0, 0.0, 0.10]), (1, 5, 1))
        reward.update(
            self.state([0.0, 0.0, -1.0], palm_z=0.07, fingertip_pad_positions=pads),
            np.zeros(1, dtype=bool),
        )

        pads[0, 4] = np.array([0.0, 0.0, 0.030])
        r_surface = reward.update(
            self.state([0.0, 0.0, -1.0], palm_z=0.07, fingertip_pad_positions=pads),
            np.zeros(1, dtype=bool),
        )
        self.assertGreater(float(r_surface.terms["fingertip_distance"][0]), 0.0)

        pads[0, 4] = np.array([0.0, 0.0, 0.0])
        r_inside = reward.update(
            self.state([0.0, 0.0, -1.0], palm_z=0.07, fingertip_pad_positions=pads),
            np.zeros(1, dtype=bool),
        )
        self.assertAlmostEqual(float(r_inside.terms["fingertip_distance"][0]), 0.0, places=6)

    def test_fingertip_distance_reentry_does_not_jump(self):
        reward = self.make_fingertip_reward()
        pads = np.tile(np.array([0.0, 0.0, 0.10]), (1, 5, 1))
        reward.update(
            self.state([0.0, 0.0, -1.0], palm_z=0.07, fingertip_pad_positions=pads),
            np.zeros(1, dtype=bool),
        )

        r_out = reward.update(
            self.state([0.0, 0.0, -1.0], palm_z=0.425, fingertip_pad_positions=pads),
            np.zeros(1, dtype=bool),
        )
        self.assertAlmostEqual(float(r_out.terms["fingertip_distance"][0]), 0.0, places=6)

        pads[0, 4] = np.array([0.0, 0.0, 0.030])
        pads[0, 3] = np.array([0.0, 0.0, 0.030])
        r_out_close = reward.update(
            self.state([0.0, 0.0, -1.0], palm_z=0.425, fingertip_pad_positions=pads),
            np.zeros(1, dtype=bool),
        )
        self.assertAlmostEqual(float(r_out_close.terms["fingertip_distance"][0]), 0.0, places=6)

        r_reenter = reward.update(
            self.state([0.0, 0.0, -1.0], palm_z=0.07, fingertip_pad_positions=pads),
            np.zeros(1, dtype=bool),
        )
        self.assertAlmostEqual(float(r_reenter.terms["fingertip_distance"][0]), 0.0, places=6)

    def test_fingertip_distance_requires_valid_pad_positions(self):
        reward = self.make_fingertip_reward()
        with self.assertRaises(ValueError):
            reward.update(
                self.state([0.0, 0.0, -1.0], palm_z=0.07),
                np.zeros(1, dtype=bool),
            )
        with self.assertRaises(ValueError):
            reward.update(
                self.state(
                    [0.0, 0.0, -1.0],
                    palm_z=0.07,
                    fingertip_pad_positions=np.zeros((1, 5, 2)),
                ),
                np.zeros(1, dtype=bool),
            )

    def test_stage1_contact_reward_is_disabled(self):
        reward = self.make_stage1_reward()
        common = dict(
            finger_closure=np.zeros(1),
            finger_contacts=np.ones((1, 5), dtype=bool),
            grasp_valid=np.zeros(1, dtype=bool),
            stable=np.zeros(1, dtype=bool),
            success=np.zeros(1, dtype=bool),
        )
        r = reward.update(
            self.state([0.0, 0.0, -1.0], palm_z=0.07, **common),
            np.zeros(1, dtype=bool),
        )
        self.assertNotIn("contact", r.terms)
        self.assertNotIn("arm_table_safety", r.terms)

    def test_stage1_grasp_lift_hold_and_success_terms(self):
        reward = self.make_stage1_reward()
        common = dict(
            finger_closure=np.zeros(1),
            grasp_valid=np.ones(1, dtype=bool),
            stable=np.zeros(1, dtype=bool),
            success=np.zeros(1, dtype=bool),
        )
        none = dict(
            finger_closure=np.zeros(1),
            grasp_valid=np.zeros(1, dtype=bool),
            stable=np.zeros(1, dtype=bool),
            success=np.zeros(1, dtype=bool),
        )
        reward.update(
            self.state([0.0, 0.0, -1.0], palm_z=0.07, cube_z=0.0, **none),
            np.zeros(1, dtype=bool),
        )
        r_grasp = reward.update(
            self.state([0.0, 0.0, -1.0], palm_z=0.07, cube_z=0.0, **common),
            np.zeros(1, dtype=bool),
        )
        self.assertAlmostEqual(float(r_grasp.terms["grasp_base"][0]), 0.2, places=6)
        self.assertAlmostEqual(float(r_grasp.terms["grasp_lift"][0]), 0.0, places=6)
        self.assertAlmostEqual(float(r_grasp.terms["lift"][0]), 0.0, places=6)
        self.assertAlmostEqual(float(r_grasp.terms["lift_milestone"][0]), 0.0, places=6)

        r_lift = reward.update(
            self.state([0.0, 0.0, -1.0], palm_z=0.07, cube_z=0.03, **common),
            np.zeros(1, dtype=bool),
        )
        self.assertAlmostEqual(float(r_lift.terms["grasp_base"][0]), 0.18, places=6)
        self.assertAlmostEqual(float(r_lift.terms["grasp_lift"][0]), 0.3, places=6)
        self.assertAlmostEqual(float(r_lift.terms["lift"][0]), 5.625, places=5)
        self.assertAlmostEqual(float(r_lift.terms["lift_milestone"][0]), 0.0, places=6)

        r_more = reward.update(
            self.state([0.0, 0.0, -1.0], palm_z=0.07, cube_z=0.06, **common),
            np.zeros(1, dtype=bool),
        )
        self.assertAlmostEqual(float(r_more.terms["grasp_base"][0]), 0.162, places=6)
        self.assertAlmostEqual(float(r_more.terms["grasp_lift"][0]), 0.54, places=6)
        self.assertAlmostEqual(float(r_more.terms["lift"][0]), 5.625, places=5)
        self.assertAlmostEqual(float(r_more.terms["lift_milestone"][0]), 0.0, places=6)

        r_drop = reward.update(
            self.state([0.0, 0.0, -1.0], palm_z=0.07, cube_z=0.06, **none),
            np.zeros(1, dtype=bool),
        )
        self.assertAlmostEqual(float(r_drop.terms["grasp_base"][0]), 0.0, places=6)
        self.assertAlmostEqual(float(r_drop.terms["grasp_lift"][0]), 0.0, places=6)
        self.assertAlmostEqual(float(r_drop.terms["lift"][0]), -11.25, places=5)
        self.assertAlmostEqual(float(r_drop.terms["lift_milestone"][0]), 0.0, places=6)

        r_stable = reward.update(
            self.state(
                [0.0, 0.0, -1.0],
                palm_z=0.07,
                cube_z=0.08,
                **{
                    **common,
                    "stable": np.ones(1, dtype=bool),
                    "success": np.ones(1, dtype=bool),
                },
            ),
            np.zeros(1, dtype=bool),
        )
        self.assertAlmostEqual(float(r_stable.terms["grasp_base"][0]), 0.1458, places=6)
        self.assertAlmostEqual(float(r_stable.terms["grasp_lift"][0]), 0.648, places=6)
        self.assertAlmostEqual(float(r_stable.terms["lift"][0]), 15.0, places=5)
        self.assertAlmostEqual(float(r_stable.terms["lift_milestone"][0]), 3.0, places=6)
        self.assertAlmostEqual(float(r_stable.terms["hold"][0]), 0.5, places=6)
        self.assertAlmostEqual(float(r_stable.terms["success"][0]), 30.0, places=6)

        r_success_again = reward.update(
            self.state(
                [0.0, 0.0, -1.0],
                palm_z=0.07,
                cube_z=0.08,
                **{
                    **common,
                    "stable": np.ones(1, dtype=bool),
                    "success": np.ones(1, dtype=bool),
                },
            ),
            np.zeros(1, dtype=bool),
        )
        self.assertAlmostEqual(float(r_success_again.terms["grasp_base"][0]), 0.13122, places=6)
        self.assertAlmostEqual(float(r_success_again.terms["grasp_lift"][0]), 0.5832, places=6)
        self.assertAlmostEqual(float(r_success_again.terms["lift"][0]), 0.0, places=6)
        self.assertAlmostEqual(float(r_success_again.terms["hold"][0]), 0.5, places=6)
        self.assertAlmostEqual(float(r_success_again.terms["success"][0]), 0.0, places=6)

    def test_stage1_grasp_rewards_are_bounded_and_lift_scaled(self):
        common = dict(
            finger_closure=np.zeros(1),
            grasp_valid=np.ones(1, dtype=bool),
            stable=np.zeros(1, dtype=bool),
            success=np.zeros(1, dtype=bool),
        )
        table_reward = self.make_stage1_reward()
        table_base = []
        for _ in range(100):
            r = table_reward.update(
                self.state([0.0, 0.0, -1.0], palm_z=0.07, cube_z=0.0, **common),
                np.zeros(1, dtype=bool),
            )
            table_base.append(float(r.terms["grasp_base"][0]))
            self.assertAlmostEqual(float(r.terms["grasp_lift"][0]), 0.0, places=6)
        self.assertAlmostEqual(table_base[0], 0.2, places=6)
        self.assertAlmostEqual(table_base[1], 0.18, places=6)
        self.assertLess(table_base[-1], 1e-3)
        self.assertLessEqual(sum(table_base), 2.0 + 1e-5)

        lifted_reward = self.make_stage1_reward()
        base_rewards, lift_rewards, milestones = [], [], []
        for _ in range(100):
            r = lifted_reward.update(
                self.state([0.0, 0.0, -1.0], palm_z=0.07, cube_z=0.08, **common),
                np.zeros(1, dtype=bool),
            )
            base_rewards.append(float(r.terms["grasp_base"][0]))
            lift_rewards.append(float(r.terms["grasp_lift"][0]))
            milestones.append(float(r.terms["lift_milestone"][0]))
        self.assertAlmostEqual(base_rewards[0], 0.2, places=6)
        self.assertAlmostEqual(lift_rewards[0], 0.8, places=6)
        self.assertAlmostEqual(lift_rewards[1], 0.72, places=6)
        self.assertLessEqual(sum(base_rewards), 2.0 + 1e-5)
        self.assertLessEqual(sum(lift_rewards), 8.0 + 1e-5)
        self.assertLessEqual(sum(base_rewards) + sum(lift_rewards), 10.0 + 1e-5)
        self.assertAlmostEqual(milestones[0], 3.0, places=6)
        self.assertAlmostEqual(sum(milestones), 3.0, places=6)

    def test_stage1_overlift_penalty_starts_at_35cm_and_caps(self):
        reward = self.make_stage1_reward(overlift_penalty_weight=0.5)
        common = dict(
            finger_closure=np.zeros(1),
            grasp_valid=np.zeros(1, dtype=bool),
            stable=np.zeros(1, dtype=bool),
            success=np.zeros(1, dtype=bool),
        )
        rewards = []
        for cube_z in (0.35, 0.38, 0.45, 0.55):
            r = reward.update(
                self.state([0.0, 0.0, -1.0], palm_z=0.07, cube_z=cube_z, **common),
                np.zeros(1, dtype=bool),
            )
            rewards.append(float(r.terms["overlift_penalty"][0]))
        self.assertAlmostEqual(rewards[0], 0.0, places=6)
        self.assertAlmostEqual(rewards[1], -0.045, places=6)
        self.assertAlmostEqual(rewards[2], -0.5, places=6)
        self.assertAlmostEqual(rewards[3], -0.5, places=6)

    def test_stage1_collision_penalty_uses_configured_weight(self):
        reward = self.make_stage1_reward()
        common = dict(
            finger_closure=np.zeros(1),
            grasp_valid=np.zeros(1, dtype=bool),
            stable=np.zeros(1, dtype=bool),
            success=np.zeros(1, dtype=bool),
        )
        r = reward.update(
            self.state([0.0, 0.0, -1.0], palm_z=0.07, **common),
            np.ones(1, dtype=bool),
        )
        self.assertAlmostEqual(float(r.terms["collision_penalty"][0]), -5.0, places=6)

    def test_stage1_velocity_penalty_is_gated_and_bounded(self):
        reward = self.make_stage1_reward(
            linear_velocity_penalty_weight=0.4,
            angular_velocity_penalty_weight=0.25,
        )
        common = dict(
            finger_closure=np.zeros(1),
            grasp_valid=np.ones(1, dtype=bool),
            stable=np.zeros(1, dtype=bool),
            success=np.zeros(1, dtype=bool),
        )
        r_below_lift = reward.update(
            self.state(
                [0.0, 0.0, -1.0],
                palm_z=0.07,
                cube_z=0.0,
                cube_linear_velocity=np.array([[0.5, 0.0, 0.0]]),
                cube_angular_velocity=np.array([[0.0, 0.0, 10.0]]),
                **common,
            ),
            np.zeros(1, dtype=bool),
        )
        self.assertAlmostEqual(
            float(r_below_lift.terms["velocity_penalty"][0]), 0.0, places=6
        )

        r_mid = reward.update(
            self.state(
                [0.0, 0.0, -1.0],
                palm_z=0.07,
                cube_z=0.08,
                cube_linear_velocity=np.array([[0.5, 0.0, 0.0]]),
                cube_angular_velocity=np.array([[0.0, 0.0, 10.0]]),
                **common,
            ),
            np.zeros(1, dtype=bool),
        )
        self.assertAlmostEqual(
            float(r_mid.terms["velocity_penalty"][0]), -0.527778, places=6
        )

        r_cap = reward.update(
            self.state(
                [0.0, 0.0, -1.0],
                palm_z=0.07,
                cube_z=0.08,
                cube_linear_velocity=np.array([[2.0, 0.0, 0.0]]),
                cube_angular_velocity=np.array([[0.0, 0.0, 40.0]]),
                **common,
            ),
            np.zeros(1, dtype=bool),
        )
        self.assertAlmostEqual(
            float(r_cap.terms["velocity_penalty"][0]), -0.65, places=6
        )

        no_grasp = dict(common, grasp_valid=np.zeros(1, dtype=bool))
        r_no_grasp = reward.update(
            self.state(
                [0.0, 0.0, -1.0],
                palm_z=0.07,
                cube_z=0.08,
                cube_linear_velocity=np.array([[0.5, 0.0, 0.0]]),
                cube_angular_velocity=np.array([[0.0, 0.0, 10.0]]),
                **no_grasp,
            ),
            np.zeros(1, dtype=bool),
        )
        self.assertAlmostEqual(
            float(r_no_grasp.terms["velocity_penalty"][0]), 0.0, places=6
        )

        with self.assertRaises(ValueError):
            reward.update(
                self.state([0.0, 0.0, -1.0], palm_z=0.07, cube_z=0.08, **common),
                np.zeros(1, dtype=bool),
            )

    def test_tool0_velocity_penalty_is_global_and_bounded(self):
        reward = self.make_stage1_reward(
            tool0_linear_velocity_penalty_weight=0.2,
            tool0_angular_velocity_penalty_weight=0.1,
        )
        common = dict(
            finger_closure=np.zeros(1),
            grasp_valid=np.zeros(1, dtype=bool),
            stable=np.zeros(1, dtype=bool),
            success=np.zeros(1, dtype=bool),
        )
        r_mid = reward.update(
            self.state(
                [0.0, 0.0, -1.0],
                palm_z=0.07,
                tool0_linear_velocity=np.array([[0.4, 0.0, 0.0]]),
                tool0_angular_velocity=np.array([[0.0, 0.0, 3.0]]),
                **common,
            ),
            np.zeros(1, dtype=bool),
        )
        self.assertAlmostEqual(
            float(r_mid.terms["tool0_velocity_penalty"][0]), -0.075, places=6
        )

        r_cap = reward.update(
            self.state(
                [0.0, 0.0, -1.0],
                palm_z=0.07,
                tool0_linear_velocity=np.array([[2.0, 0.0, 0.0]]),
                tool0_angular_velocity=np.array([[0.0, 0.0, 20.0]]),
                **common,
            ),
            np.zeros(1, dtype=bool),
        )
        self.assertAlmostEqual(
            float(r_cap.terms["tool0_velocity_penalty"][0]), -0.30, places=6
        )

        with self.assertRaises(ValueError):
            reward.update(
                self.state([0.0, 0.0, -1.0], palm_z=0.07, **common),
                np.zeros(1, dtype=bool),
            )

    def test_drop_penalty_fires_on_failure_signal(self):
        reward = self.make_stage1_reward(drop_penalty_weight=25.0)
        common = dict(
            finger_closure=np.zeros(1),
            grasp_valid=np.zeros(1, dtype=bool),
            stable=np.zeros(1, dtype=bool),
            success=np.zeros(1, dtype=bool),
        )
        r_running = reward.update(
            self.state(
                [0.0, 0.0, -1.0],
                palm_z=0.07,
                drop_failed=np.zeros(1, dtype=bool),
                **common,
            ),
            np.zeros(1, dtype=bool),
        )
        self.assertAlmostEqual(
            float(r_running.terms["drop_penalty"][0]), 0.0, places=6
        )

        r_failed = reward.update(
            self.state(
                [0.0, 0.0, -1.0],
                palm_z=0.07,
                drop_failed=np.ones(1, dtype=bool),
                **common,
            ),
            np.zeros(1, dtype=bool),
        )
        self.assertAlmostEqual(
            float(r_failed.terms["drop_penalty"][0]), -25.0, places=6
        )

        with self.assertRaises(ValueError):
            reward.update(
                self.state([0.0, 0.0, -1.0], palm_z=0.07, **common),
                np.zeros(1, dtype=bool),
            )

    def test_stage1_requires_stage1_inputs_when_enabled(self):
        reward = self.make_stage1_reward()
        with self.assertRaises(ValueError):
            reward.update(
                self.state([0.0, 0.0, -1.0], palm_z=0.125),
                np.zeros(1, dtype=bool),
            )
    def test_invalid_config_and_inputs_are_rejected(self):
        half_extents = np.array([0.025, 0.025, 0.025])
        with self.assertRaises(ValueError):
            RewardFunction(
                RewardConfig(),
                num_envs=1,
                cube_half_extents=half_extents,
                thumb_finger_index=3,
                index_finger_index=3,
            )
        with self.assertRaises(ValueError):
            RewardFunction(
                RewardConfig(approach_max_distance=0.0),
                num_envs=1,
                cube_half_extents=half_extents,
            )
        with self.assertRaises(ValueError):
            RewardFunction(
                RewardConfig(approach_min_distance=0.4, approach_max_distance=0.4),
                num_envs=1,
                cube_half_extents=half_extents,
            )
        with self.assertRaises(ValueError):
            self.update(self.state([0.0, 0.0, -1.0], action=np.zeros((1, 9))))
        for bad_decay in (0.0, 1.0):
            with self.assertRaises(ValueError):
                RewardFunction(
                    RewardConfig(grasp_decay=bad_decay),
                    num_envs=1,
                    cube_half_extents=half_extents,
                )
        with self.assertRaises(ValueError):
            RewardFunction(
                RewardConfig(overlift_height=-0.01),
                num_envs=1,
                cube_half_extents=half_extents,
            )
        with self.assertRaises(ValueError):
            RewardFunction(
                RewardConfig(overlift_span=0.0),
                num_envs=1,
                cube_half_extents=half_extents,
            )
        with self.assertRaises(ValueError):
            RewardFunction(
                RewardConfig(grasp_table_fraction=1.1),
                num_envs=1,
                cube_half_extents=half_extents,
            )
        with self.assertRaises(ValueError):
            RewardFunction(
                RewardConfig(grasp_lift_threshold=-0.01),
                num_envs=1,
                cube_half_extents=half_extents,
            )
        with self.assertRaises(ValueError):
            RewardFunction(
                RewardConfig(linear_velocity_scale=0.0),
                num_envs=1,
                cube_half_extents=half_extents,
            )
        with self.assertRaises(ValueError):
            RewardFunction(
                RewardConfig(angular_velocity_scale=0.0),
                num_envs=1,
                cube_half_extents=half_extents,
            )
        with self.assertRaises(ValueError):
            RewardFunction(
                RewardConfig(tool0_linear_velocity_scale=0.0),
                num_envs=1,
                cube_half_extents=half_extents,
            )
        with self.assertRaises(ValueError):
            RewardFunction(
                RewardConfig(tool0_angular_velocity_scale=0.0),
                num_envs=1,
                cube_half_extents=half_extents,
            )

    def test_approach_uses_per_env_cube_half_extents(self):
        reward = RewardFunction(
            RewardConfig(
                approach_weight=1.0,
                smooth_weight=0.0,
                collision_penalty=0.0,
            ),
            num_envs=2,
            cube_half_extents=np.array([0.025, 0.025, 0.025]),
        )
        half_extents = np.array(
            [[0.02, 0.02, 0.02], [0.03, 0.03, 0.03]], dtype=float
        )
        common = dict(
            palm_normal_world=np.tile([0.0, 0.0, -1.0], (2, 1)),
            cube_position_world=np.zeros((2, 3), dtype=float),
            cube_quaternion_xyzw=np.tile([0.0, 0.0, 0.0, 1.0], (2, 1)),
            action=np.zeros((2, 10), dtype=float),
            previous_action=np.zeros((2, 10), dtype=float),
            cube_half_extents=half_extents,
        )
        far_inputs = RewardInputs(
            palm_position_world=np.tile([0.0, 0.0, 0.425], (2, 1)),
            **common,
        )
        reward.update(far_inputs, np.zeros(2, dtype=bool))
        close_inputs = RewardInputs(
            palm_position_world=np.tile([0.0, 0.0, 0.225], (2, 1)),
            **common,
        )
        report = reward.update(close_inputs, np.zeros(2, dtype=bool))
        np.testing.assert_allclose(
            report.terms["approach"], [0.4875, 0.5], atol=1e-7
        )

    def test_lift_rewards_use_per_env_initial_cube_z(self):
        reward = RewardFunction(
            RewardConfig(
                approach_weight=0.0,
                smooth_weight=0.0,
                collision_penalty=0.0,
                grasp_weight=1.0,
                grasp_decay=0.9,
                grasp_table_fraction=0.2,
                grasp_lift_threshold=0.01,
                lift_weight=15.0,
                lift_height=0.08,
                lift_milestone_bonus=3.0,
            ),
            num_envs=2,
            cube_half_extents=np.array([0.025, 0.025, 0.025]),
            action_dim=10,
            initial_cube_z=0.0,
        )
        inputs = RewardInputs(
            palm_position_world=np.tile([0.0, 0.0, 0.2], (2, 1)),
            palm_normal_world=np.tile([0.0, 0.0, -1.0], (2, 1)),
            cube_position_world=np.tile([0.0, 0.0, 0.08], (2, 1)),
            cube_quaternion_xyzw=np.tile([0.0, 0.0, 0.0, 1.0], (2, 1)),
            action=np.zeros((2, 10), dtype=float),
            previous_action=np.zeros((2, 10), dtype=float),
            finger_closure=np.zeros(2, dtype=float),
            grasp_valid=np.ones(2, dtype=bool),
            stable=np.zeros(2, dtype=bool),
            success=np.zeros(2, dtype=bool),
            initial_cube_z=np.array([0.0, 0.01], dtype=float),
        )
        report = reward.update(inputs, np.zeros(2, dtype=bool))
        np.testing.assert_allclose(report.terms["grasp_lift"], [0.8, 0.7], atol=1e-7)
        np.testing.assert_allclose(report.terms["lift"], [15.0, 13.125], atol=1e-7)
        np.testing.assert_allclose(report.terms["lift_milestone"], [3.0, 0.0], atol=1e-7)

    def test_index_contact_bonus_requires_thumb_index_and_other_and_awards_once(self):
        reward = RewardFunction(
            RewardConfig(
                approach_weight=0.0,
                smooth_weight=0.0,
                collision_penalty=0.0,
                index_contact_bonus=5.0,
            ),
            num_envs=1,
            cube_half_extents=np.array([0.025, 0.025, 0.025]),
            action_dim=10,
        )
        contacts = np.array(
            [[False, False, False, True, True]], dtype=bool
        )
        state = self.state(
            [0.0, 0.0, -1.0], palm_z=0.2, finger_contacts=contacts
        )
        r = reward.update(state, np.zeros(1, dtype=bool))
        self.assertAlmostEqual(float(r.terms["index_contact"][0]), 0.0)

        contacts[0, 2] = True
        state = self.state(
            [0.0, 0.0, -1.0], palm_z=0.2, finger_contacts=contacts
        )
        r = reward.update(state, np.zeros(1, dtype=bool))
        self.assertAlmostEqual(float(r.terms["index_contact"][0]), 5.0)
        r = reward.update(state, np.zeros(1, dtype=bool))
        self.assertAlmostEqual(float(r.terms["index_contact"][0]), 0.0)

        reward.reset([0])
        r = reward.update(state, np.zeros(1, dtype=bool))
        self.assertAlmostEqual(float(r.terms["index_contact"][0]), 5.0)

    def test_index_success_bonus_requires_success_and_index_contact_and_awards_once(self):
        reward = RewardFunction(
            RewardConfig(
                approach_weight=0.0,
                smooth_weight=0.0,
                collision_penalty=0.0,
                index_success_bonus=10.0,
            ),
            num_envs=1,
            cube_half_extents=np.array([0.025, 0.025, 0.025]),
            action_dim=10,
        )
        contacts = np.array(
            [[False, False, False, True, False]], dtype=bool
        )
        state = self.state(
            [0.0, 0.0, -1.0],
            palm_z=0.2,
            success=np.array([True]),
            finger_contacts=contacts,
        )
        r = reward.update(state, np.zeros(1, dtype=bool))
        self.assertAlmostEqual(float(r.terms["index_success"][0]), 10.0)
        r = reward.update(state, np.zeros(1, dtype=bool))
        self.assertAlmostEqual(float(r.terms["index_success"][0]), 0.0)

        reward.reset([0])
        no_index = np.array(
            [[True, True, True, False, True]], dtype=bool
        )
        state = self.state(
            [0.0, 0.0, -1.0],
            palm_z=0.2,
            success=np.array([True]),
            finger_contacts=no_index,
        )
        r = reward.update(state, np.zeros(1, dtype=bool))
        self.assertAlmostEqual(float(r.terms["index_success"][0]), 0.0)

        reward.reset([0])
        state = self.state(
            [0.0, 0.0, -1.0],
            palm_z=0.2,
            success=np.array([False]),
            finger_contacts=contacts,
        )
        r = reward.update(state, np.zeros(1, dtype=bool))
        self.assertAlmostEqual(float(r.terms["index_success"][0]), 0.0)

    def test_index_contact_duration_reward_grows_with_streak_and_is_bounded(self):
        reward = RewardFunction(
            RewardConfig(
                approach_weight=0.0,
                smooth_weight=0.0,
                collision_penalty=0.0,
                index_contact_duration_weight=0.1,
                index_contact_duration_steps=3.0,
            ),
            num_envs=1,
            cube_half_extents=np.array([0.025, 0.025, 0.025]),
            action_dim=10,
        )
        contacts = np.array(
            [[False, False, True, True, True]], dtype=bool
        )
        state = self.state(
            [0.0, 0.0, -1.0], palm_z=0.2, finger_contacts=contacts
        )
        rewards = [
            float(
                reward.update(state, np.zeros(1, dtype=bool)).terms[
                    "index_contact_duration"
                ][0]
            )
            for _ in range(4)
        ]
        np.testing.assert_allclose(rewards, [0.1, 0.2, 0.3, 0.0], atol=1e-7)

        reward.reset([0])
        no_contact = np.zeros((1, 5), dtype=bool)
        no_contact_state = self.state(
            [0.0, 0.0, -1.0], palm_z=0.2, finger_contacts=no_contact
        )
        first = reward.update(state, np.zeros(1, dtype=bool)).terms[
            "index_contact_duration"
        ][0]
        gap = reward.update(no_contact_state, np.zeros(1, dtype=bool)).terms[
            "index_contact_duration"
        ][0]
        restart = reward.update(state, np.zeros(1, dtype=bool)).terms[
            "index_contact_duration"
        ][0]
        second = reward.update(state, np.zeros(1, dtype=bool)).terms[
            "index_contact_duration"
        ][0]
        np.testing.assert_allclose(
            [first, gap, restart, second], [0.1, 0.0, 0.1, 0.2], atol=1e-7
        )

    def test_index_fingertip_distance_potential_uses_gate_and_baseline(self):
        reward = RewardFunction(
            RewardConfig(
                approach_weight=0.0,
                smooth_weight=0.0,
                collision_penalty=0.0,
                fingertip_distance_weight=0.0,
                index_fingertip_distance_weight=2.0,
            ),
            num_envs=1,
            cube_half_extents=np.array([0.025, 0.025, 0.025]),
            action_dim=10,
        )
        pads_far = np.tile(np.array([0.0, 0.0, 0.10]), (1, 5, 1))
        pads_close = pads_far.copy()
        pads_close[0, 3] = np.array([0.0, 0.0, 0.03])

        far = reward.update(
            self.state([0.0, 0.0, -1.0], palm_z=0.06, fingertip_pad_positions=pads_far),
            np.zeros(1, dtype=bool),
        )
        self.assertAlmostEqual(float(far.terms["index_fingertip_distance"][0]), 0.0)

        close = reward.update(
            self.state([0.0, 0.0, -1.0], palm_z=0.06, fingertip_pad_positions=pads_close),
            np.zeros(1, dtype=bool),
        )
        far_closeness = 1.0 - 0.075 / 0.12
        close_closeness = 1.0 - 0.005 / 0.12
        expected = 2.0 * (close_closeness - far_closeness)
        self.assertAlmostEqual(
            float(close.terms["index_fingertip_distance"][0]), expected, places=6
        )

        outside = reward.update(
            self.state([0.0, 0.0, -1.0], palm_z=0.20, fingertip_pad_positions=pads_close),
            np.zeros(1, dtype=bool),
        )
        self.assertAlmostEqual(float(outside.terms["index_fingertip_distance"][0]), 0.0)

        reenter = reward.update(
            self.state([0.0, 0.0, -1.0], palm_z=0.06, fingertip_pad_positions=pads_far),
            np.zeros(1, dtype=bool),
        )
        self.assertAlmostEqual(float(reenter.terms["index_fingertip_distance"][0]), 0.0)


if __name__ == "__main__":
    unittest.main()