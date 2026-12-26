import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from grasp_rl import specs
from grasp_rl.envs import isaac_vec_env as vec_env_module
from grasp_rl.envs.isaac_vec_env import (
    ContactSettings,
    CubeMassRandomizationConfig,
    CubeRandomizationConfig,
    CubeSizeRandomizationConfig,
    EnvConfigBundle,
    IsaacVecEnv,
    load_env_config,
    sample_cube_edge_lengths,
    sample_cube_initial_poses,
    sample_cube_masses,
)
from grasp_rl.quaternion import quat_xyzw_to_matrix

try:
    from gymnasium import spaces
    from stable_baselines3.common.vec_env import VecEnv

    HAS_SB3 = True
except ImportError:
    spaces = None
    VecEnv = object
    HAS_SB3 = False

try:
    import torch

    HAS_CUDA = bool(torch.cuda.is_available())
except ImportError:
    HAS_CUDA = False

HAS_ISAAC = bool(getattr(vec_env_module, "_ISAACGYM_IMPORTABLE", False)) and HAS_SB3 and HAS_CUDA

ROOT = Path(__file__).resolve().parents[2]
ENV_CONFIG = ROOT / "ppo" / "configs" / "env_stage1.json"
REWARD_CONFIG = ROOT / "ppo" / "configs" / "reward_stage1.json"
ENV_GRASP_CONFIG = ROOT / "ppo" / "configs" / "env_grasp.json"
REWARD_GRASP_CONFIG = ROOT / "ppo" / "configs" / "reward_grasp.json"


class IsaacVecEnvConfigTest(unittest.TestCase):
    def setUp(self):
        self.bundle = load_env_config(ENV_CONFIG, REWARD_CONFIG)

    def test_stage1_bundle_contents(self):
        bundle = self.bundle
        self.assertIsInstance(bundle, EnvConfigBundle)
        self.assertEqual(bundle.scene.num_envs, 1)
        self.assertTrue(bundle.action_space_path.is_file())
        self.assertEqual(bundle.frozen_action_joints, specs.DEFAULT_FROZEN_JOINTS)
        self.assertEqual(bundle.termination.mode, "pregrasp")
        self.assertTrue(bundle.coupling_config_path.is_file())
        self.assertTrue(bundle.palm_sensors_path.is_file())
        self.assertAlmostEqual(bundle.reward.approach_weight, 4.0)
        self.assertAlmostEqual(bundle.reward.approach_max_distance, 0.4)
        self.assertAlmostEqual(bundle.reward.approach_min_distance, 0.01)
        self.assertAlmostEqual(bundle.reward.smooth_weight, 0.01)
        self.assertAlmostEqual(bundle.reward.collision_penalty, 2.0)
        self.assertEqual(bundle.termination.max_steps, specs.MAX_EPISODE_STEPS)
        self.assertEqual(bundle.termination.pregrasp_hold_steps, 15)
        self.assertAlmostEqual(
            bundle.termination.pregrasp_angle_threshold_deg, 30.0
        )
        self.assertAlmostEqual(
            bundle.termination.pregrasp_distance_threshold, 0.12
        )
        self.assertAlmostEqual(bundle.termination.table_top_z, 0.800)
        self.assertAlmostEqual(bundle.termination.table_half_x, 0.7)
        self.assertAlmostEqual(bundle.termination.table_half_y, 1.0)
        self.assertEqual(
            bundle.fingertip_links,
            (
                ("little", "hw_Link9"),
                ("ring", "hw_Link10"),
                ("middle", "hw_Link11"),
                ("index", "hw_Link12"),
                ("thumb", "hw_Link16"),
            ),
        )
        self.assertIsInstance(bundle.contact, ContactSettings)
        self.assertAlmostEqual(bundle.contact.finger_force_threshold, 0.5)
        self.assertAlmostEqual(bundle.contact.hand_table_force_threshold, 10.0)
        self.assertAlmostEqual(bundle.contact.arm_table_force_threshold, 50.0)
        self.assertAlmostEqual(bundle.contact.arm_cube_force_threshold, 20.0)
        self.assertEqual(bundle.contact.sustain_steps, 3)
        self.assertAlmostEqual(bundle.proximity_max_distance, 0.10)
        self.assertFalse(bundle.cube_randomization.enabled)
        self.assertFalse(bundle.cube_mass_randomization.enabled)
        self.assertFalse(bundle.cube_size_randomization.enabled)

    def test_grasp_bundle_configures_rewards_and_termination(self):
        bundle = load_env_config(ENV_GRASP_CONFIG, REWARD_GRASP_CONFIG)
        self.assertEqual(bundle.frozen_action_joints, specs.DEFAULT_FROZEN_JOINTS)
        self.assertEqual(bundle.termination.mode, "grasp")
        self.assertAlmostEqual(bundle.termination.grasp_lift_height, 0.08)
        self.assertEqual(bundle.termination.grasp_stable_steps, 15)
        self.assertAlmostEqual(bundle.termination.drop_detect_height, 0.08)
        self.assertEqual(bundle.termination.drop_fail_steps, 9)
        self.assertAlmostEqual(bundle.termination.initial_cube_z, 0.827)
        self.assertAlmostEqual(bundle.reward.approach_weight, 6.0)
        self.assertAlmostEqual(bundle.reward.smooth_weight, 0.003)
        self.assertAlmostEqual(bundle.reward.collision_penalty, 5.0)
        self.assertAlmostEqual(bundle.reward.finger_closure_weight, 1.0)
        self.assertAlmostEqual(bundle.reward.closure_max_distance, 0.05)
        self.assertAlmostEqual(bundle.reward.closure_target, 0.5)
        self.assertAlmostEqual(bundle.reward.fingertip_distance_weight, 4.0)
        self.assertAlmostEqual(bundle.reward.index_fingertip_distance_weight, 2.0)
        self.assertAlmostEqual(bundle.reward.fingertip_max_distance, 0.12)
        self.assertAlmostEqual(bundle.reward.fingertip_min_distance, 0.005)
        self.assertAlmostEqual(bundle.reward.contact_weight, 0.0)
        self.assertAlmostEqual(bundle.reward.index_contact_bonus, 5.0)
        self.assertAlmostEqual(bundle.reward.index_success_bonus, 10.0)
        self.assertAlmostEqual(bundle.reward.index_contact_duration_weight, 0.2)
        self.assertAlmostEqual(bundle.reward.index_contact_duration_steps, 15.0)
        self.assertAlmostEqual(bundle.reward.grasp_weight, 1.0)
        self.assertAlmostEqual(bundle.reward.grasp_decay, 0.9)
        self.assertAlmostEqual(bundle.reward.grasp_table_fraction, 0.2)
        self.assertAlmostEqual(bundle.reward.grasp_lift_threshold, 0.01)
        self.assertAlmostEqual(bundle.reward.lift_weight, 15.0)
        self.assertAlmostEqual(bundle.reward.lift_height, 0.08)
        self.assertAlmostEqual(bundle.reward.lift_milestone_bonus, 3.0)
        self.assertAlmostEqual(bundle.reward.linear_velocity_penalty_weight, 0.4)
        self.assertAlmostEqual(bundle.reward.angular_velocity_penalty_weight, 0.25)
        self.assertAlmostEqual(bundle.reward.linear_velocity_scale, 0.6)
        self.assertAlmostEqual(bundle.reward.angular_velocity_scale, 10.0)
        self.assertAlmostEqual(bundle.reward.tool0_linear_velocity_penalty_weight, 0.2)
        self.assertAlmostEqual(bundle.reward.tool0_angular_velocity_penalty_weight, 0.1)
        self.assertAlmostEqual(bundle.reward.tool0_linear_velocity_scale, 0.8)
        self.assertAlmostEqual(bundle.reward.tool0_angular_velocity_scale, 6.0)
        self.assertAlmostEqual(bundle.reward.drop_penalty_weight, 25.0)
        self.assertAlmostEqual(bundle.reward.hold_weight, 0.5)
        self.assertAlmostEqual(bundle.reward.success_bonus, 30.0)
        self.assertAlmostEqual(bundle.reward.overlift_penalty_weight, 0.5)
        self.assertAlmostEqual(bundle.reward.overlift_height, 0.35)
        self.assertAlmostEqual(bundle.reward.overlift_span, 0.10)
        self.assertTrue(bundle.cube_randomization.enabled)
        self.assertEqual(bundle.cube_randomization.x_range, (0.20, 0.30))
        self.assertEqual(bundle.cube_randomization.y_range, (-0.08, 0.08))
        self.assertEqual(bundle.cube_randomization.yaw_deg_range, (0.0, 90.0))
        self.assertTrue(bundle.cube_mass_randomization.enabled)
        self.assertEqual(bundle.cube_mass_randomization.mass_range, (0.04, 0.10))
        self.assertTrue(bundle.cube_size_randomization.enabled)
        self.assertEqual(
            bundle.cube_size_randomization.edge_length_range, (0.045, 0.055)
        )

    def test_cube_randomization_sampling_is_bounded_and_seeded(self):
        config = CubeRandomizationConfig(
            enabled=True,
            x_range=(0.20, 0.30),
            y_range=(-0.08, 0.08),
            yaw_deg_range=(0.0, 90.0),
        )
        base_pose = np.array([0.25, 0.0, 0.827, 0.0, 0.0, 0.0, 1.0])
        poses_a = sample_cube_initial_poses(
            config, base_pose, np.random.default_rng(123), count=64
        )
        poses_b = sample_cube_initial_poses(
            config, base_pose, np.random.default_rng(123), count=64
        )
        np.testing.assert_allclose(poses_a, poses_b)
        self.assertTrue(np.all(poses_a[:, 0] >= 0.20))
        self.assertTrue(np.all(poses_a[:, 0] <= 0.30))
        self.assertTrue(np.all(poses_a[:, 1] >= -0.08))
        self.assertTrue(np.all(poses_a[:, 1] <= 0.08))
        np.testing.assert_allclose(poses_a[:, 2], 0.827)
        np.testing.assert_allclose(poses_a[:, 3:5], 0.0)
        yaw_deg = np.degrees(2.0 * np.arctan2(poses_a[:, 5], poses_a[:, 6]))
        self.assertTrue(np.all(yaw_deg >= 0.0))
        self.assertTrue(np.all(yaw_deg <= 90.0))
        np.testing.assert_allclose(
            poses_a[:, 5] ** 2 + poses_a[:, 6] ** 2, 1.0, atol=1e-12
        )
        self.assertGreater(float(np.ptp(yaw_deg)), 10.0)
        self.assertGreater(float(np.ptp(poses_a[:, 0])), 0.05)
        self.assertGreater(float(np.ptp(poses_a[:, 1])), 0.08)

        single_point = sample_cube_initial_poses(
            CubeRandomizationConfig(
                enabled=True,
                x_range=(0.25, 0.25),
                y_range=(0.0, 0.0),
                yaw_deg_range=(0.0, 90.0),
            ),
            base_pose,
            np.random.default_rng(2),
            count=8,
        )
        np.testing.assert_allclose(single_point[:, 0], 0.25)
        np.testing.assert_allclose(single_point[:, 1], 0.0)

        fixed = sample_cube_initial_poses(
            CubeRandomizationConfig(), base_pose, np.random.default_rng(1), count=3
        )
        np.testing.assert_allclose(fixed, np.tile(base_pose, (3, 1)))

    def test_cube_mass_sampling_is_bounded_and_seeded(self):
        config = CubeMassRandomizationConfig(
            enabled=True, mass_range=(0.04, 0.08)
        )
        masses_a = sample_cube_masses(
            config, 0.05, np.random.default_rng(321), count=64
        )
        masses_b = sample_cube_masses(
            config, 0.05, np.random.default_rng(321), count=64
        )
        np.testing.assert_allclose(masses_a, masses_b)
        self.assertTrue(np.all(masses_a >= 0.04))
        self.assertTrue(np.all(masses_a <= 0.08))
        self.assertGreater(float(np.ptp(masses_a)), 0.02)

        fixed = sample_cube_masses(
            CubeMassRandomizationConfig(), 0.05, np.random.default_rng(1), count=3
        )
        np.testing.assert_allclose(fixed, [0.05, 0.05, 0.05])

    def test_cube_edge_length_sampling_is_bounded_and_seeded(self):
        config = CubeSizeRandomizationConfig(
            enabled=True, edge_length_range=(0.045, 0.055)
        )
        edges_a = sample_cube_edge_lengths(
            config, 0.05, np.random.default_rng(456), count=64
        )
        edges_b = sample_cube_edge_lengths(
            config, 0.05, np.random.default_rng(456), count=64
        )
        np.testing.assert_allclose(edges_a, edges_b)
        self.assertTrue(np.all(edges_a >= 0.045))
        self.assertTrue(np.all(edges_a <= 0.055))
        self.assertGreater(float(np.ptp(edges_a)), 0.005)

        fixed = sample_cube_edge_lengths(
            CubeSizeRandomizationConfig(),
            0.05,
            np.random.default_rng(1),
            count=3,
        )
        np.testing.assert_allclose(fixed, [0.05, 0.05, 0.05])

    def test_invalid_cube_mass_randomization_is_rejected(self):
        base = json.loads(ENV_GRASP_CONFIG.read_text(encoding="utf-8"))
        bad_cases = [
            {"mass_range": [0.08, 0.04]},
            {"mass_range": [0.0, 0.05]},
        ]
        with tempfile.TemporaryDirectory() as temp_dir:
            for index, updates in enumerate(bad_cases):
                data = json.loads(json.dumps(base))
                data["task"]["cube_mass_randomization"].update(updates)
                for key, value in data["assets"].items():
                    data["assets"][key] = str((ENV_GRASP_CONFIG.parent / value).resolve())
                temp_path = Path(temp_dir) / f"env_mass_bad_{index}.json"
                temp_path.write_text(json.dumps(data), encoding="utf-8")
                with self.assertRaises(ValueError):
                    load_env_config(temp_path, REWARD_GRASP_CONFIG)

    def test_invalid_cube_size_randomization_is_rejected(self):
        base = json.loads(ENV_GRASP_CONFIG.read_text(encoding="utf-8"))
        bad_cases = [
            {"edge_length_range": [0.055, 0.045]},
            {"edge_length_range": [0.0, 0.05]},
            {"edge_length_range": [0.045, 0.045]},
        ]
        with tempfile.TemporaryDirectory() as temp_dir:
            for index, updates in enumerate(bad_cases):
                data = json.loads(json.dumps(base))
                data["task"]["cube_size_randomization"].update(updates)
                for key, value in data["assets"].items():
                    data["assets"][key] = str((ENV_GRASP_CONFIG.parent / value).resolve())
                temp_path = Path(temp_dir) / f"env_size_bad_{index}.json"
                temp_path.write_text(json.dumps(data), encoding="utf-8")
                with self.assertRaises(ValueError):
                    load_env_config(temp_path, REWARD_GRASP_CONFIG)

            anisotropic = json.loads(json.dumps(base))
            anisotropic["cube"]["size_xyz"] = [0.05, 0.05, 0.06]
            for key, value in anisotropic["assets"].items():
                anisotropic["assets"][key] = str(
                    (ENV_GRASP_CONFIG.parent / value).resolve()
                )
            temp_path = Path(temp_dir) / "env_size_anisotropic.json"
            temp_path.write_text(json.dumps(anisotropic), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_env_config(temp_path, REWARD_GRASP_CONFIG)

    def test_invalid_cube_randomization_is_rejected(self):
        base = json.loads(ENV_GRASP_CONFIG.read_text(encoding="utf-8"))
        bad_cases = [
            {"x_range": [0.35, 0.20]},
            {"y_range": [-1.2, 1.2]},
        ]
        with tempfile.TemporaryDirectory() as temp_dir:
            for index, updates in enumerate(bad_cases):
                data = json.loads(json.dumps(base))
                data["task"]["cube_initial_randomization"].update(updates)
                for key, value in data["assets"].items():
                    data["assets"][key] = str((ENV_GRASP_CONFIG.parent / value).resolve())
                temp_path = Path(temp_dir) / f"env_bad_{index}.json"
                temp_path.write_text(json.dumps(data), encoding="utf-8")
                with self.assertRaises(ValueError):
                    load_env_config(temp_path, REWARD_GRASP_CONFIG)

    def test_unknown_reward_key_is_rejected(self):
        data = json.loads(REWARD_CONFIG.read_text(encoding="utf-8"))
        data["reward"]["unexpected_parameter"] = 1.0
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir) / "reward_bad.json"
            temp_path.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_env_config(ENV_CONFIG, temp_path)

    def test_contact_settings_reject_invalid_threshold(self):
        with self.assertRaises(ValueError):
            ContactSettings(finger_force_threshold=0.0)
        with self.assertRaises(ValueError):
            ContactSettings(sustain_steps=0)


@unittest.skipUnless(HAS_ISAAC, "Isaac Gym with CUDA and Stable-Baselines3 is not available")
class IsaacVecEnvIntegrationTest(unittest.TestCase):
    def setUp(self):
        self.env = IsaacVecEnv(
            ENV_CONFIG,
            REWARD_CONFIG,
            num_envs=2,
            num_envs_per_row=2,
        )

    def tearDown(self):
        self.env.close()

    def step(self, actions):
        self.env.step_async(actions)
        return self.env.step_wait()

    def test_spaces_reset_and_zero_action(self):
        env = self.env
        self.assertIsInstance(env, VecEnv)
        self.assertEqual(env.num_envs, 2)
        self.assertEqual(env.observation_space.shape, (specs.OBSERVATION_DIM,))
        self.assertEqual(env.action_space.shape, (specs.ACTION_DIM,))
        self.assertEqual(env.action_joints, specs.ACTION_JOINTS)
        self.assertEqual(env.frozen_joints, specs.DEFAULT_FROZEN_JOINTS)
        self.assertEqual(env.observation_space.dtype, np.float32)
        self.assertEqual(env.action_space.dtype, np.float32)
        self.assertAlmostEqual(float(env.action_space.low[0]), -1.0)
        self.assertAlmostEqual(float(env.action_space.high[0]), 1.0)

        obs = env.reset()
        palm_asset_index = env.scene.robot_body_names.index("hw_Link20")
        expected_palm_global = int(env.scene.robot_body_indices[0, palm_asset_index])
        wrong_link_global = int(
            env.scene.robot_body_indices[0, env.scene.robot_body_names.index("hw_Link1")]
        )
        self.assertEqual(int(env._palm_body_global_indices[0]), expected_palm_global)
        self.assertNotEqual(int(env._palm_body_global_indices[0]), wrong_link_global)
        raw_state = env._gather_raw_state()
        rigid_state = env._rigid_body_state_flat.view(-1, 13).detach().cpu().numpy()
        np.testing.assert_allclose(
            raw_state.palm_link_positions[0], rigid_state[expected_palm_global, 0:3], atol=1e-6
        )
        self.assertEqual(raw_state.fingertip_pad_positions.shape, (2, 5, 3))
        self.assertTrue(np.all(np.isfinite(raw_state.fingertip_pad_positions)))
        np.testing.assert_allclose(
            raw_state.cube_positions[0], env.cube_initial_poses[0, 0:3], atol=1e-6
        )
        np.testing.assert_allclose(
            raw_state.cube_quaternions[0], env.cube_initial_poses[0, 3:7], atol=1e-6
        )
        cube_props_0 = env._gym.get_actor_rigid_body_properties(
            env.scene.envs[0], env.scene.cube_actors[0]
        )
        self.assertAlmostEqual(cube_props_0[0].mass, env.cube_masses[0], places=6)
        tool0_asset_index = env.scene.robot_body_names.index("tool0")
        tool0_global = int(env.scene.robot_body_indices[0, tool0_asset_index])
        np.testing.assert_allclose(
            raw_state.tool0_linear_velocities[0],
            rigid_state[tool0_global, 7:10],
            atol=1e-6,
        )
        np.testing.assert_allclose(
            raw_state.tool0_angular_velocities[0],
            rigid_state[tool0_global, 10:13],
            atol=1e-6,
        )
        self.assertEqual(env._thumb_finger_index, 4)
        self.assertEqual(env._index_finger_index, 3)
        for finger_index, (_, link_name) in enumerate(env.bundle.fingertip_links):
            asset_index = env.scene.robot_body_names.index(link_name)
            link_global = int(env._fingertip_body_global_indices[0, finger_index])
            self.assertEqual(
                link_global,
                int(env.scene.robot_body_indices[0, asset_index]),
            )
            link_state = rigid_state[link_global]
            expected_pad = link_state[0:3] + quat_xyzw_to_matrix(
                link_state[3:7]
            ) @ env._fingertip_pad_local[finger_index]
            np.testing.assert_allclose(
                raw_state.fingertip_pad_positions[0, finger_index],
                expected_pad,
                atol=1e-6,
            )
        # Verify the URDF limits and observation normalization use the corrected ranges.
        dof_index = {name: i for i, name in enumerate(env.scene.robot_dof_names)}
        for name in ("joint4", "joint3", "joint14", "joint1", "joint9", "joint15"):
            self.assertAlmostEqual(float(env.scene.dof_lower[dof_index[name]]), 0.0, places=6)
            self.assertAlmostEqual(float(env.scene.dof_upper[dof_index[name]]), 1.2, places=5)
        self.assertAlmostEqual(float(env.scene.dof_lower[dof_index["joint13"]]), -0.6, places=6)
        self.assertAlmostEqual(float(env.scene.dof_upper[dof_index["joint13"]]), 0.6, places=6)
        for name, expected_lower, expected_upper in (
            ("joint4", 0.0, 1.2),
            ("joint3", 0.0, 1.2),
            ("joint14", 0.0, 1.2),
            ("joint13", -0.6, 0.6),
        ):
            action_index = env.action_joints.index(name)
            self.assertAlmostEqual(
                float(env._observation_builder.joint_lower[action_index]), expected_lower, places=6
            )
            self.assertAlmostEqual(
                float(env._observation_builder.joint_upper[action_index]), expected_upper, places=5
            )
        np.testing.assert_allclose(env._finger_closure_lower, [0.0, 0.0, 0.0], atol=1e-6)
        np.testing.assert_allclose(env._finger_closure_upper, [1.2, 1.2, 1.2], atol=1e-5)

        self.assertEqual(obs.shape, (2, specs.OBSERVATION_DIM))
        self.assertEqual(obs.dtype, np.float32)
        self.assertTrue(np.all(np.isfinite(obs)))
        np.testing.assert_allclose(obs[0], obs[1], atol=1e-5)

        previous = obs[
            :,
            specs.OBSERVATION_OFFSETS["previous_action"] : specs.OBSERVATION_OFFSETS["previous_action"] + specs.ACTION_DIM,
        ]
        np.testing.assert_allclose(previous, 0.0, atol=1e-7)
        proximity = obs[
            :,
            specs.OBSERVATION_OFFSETS["palm_proximity"] : specs.OBSERVATION_OFFSETS["palm_proximity"] + 24,
        ]
        self.assertTrue(np.all(proximity >= 0.0) and np.all(proximity <= 1.0))
        vision = obs[
            :,
            specs.OBSERVATION_OFFSETS["vision_latent"] : specs.OBSERVATION_OFFSETS["vision_latent"] + 64,
        ]
        np.testing.assert_allclose(vision, 0.0, atol=1e-7)

        zeros = np.zeros((2, specs.ACTION_DIM), dtype=np.float32)
        obs_next, rewards, dones, infos = self.step(zeros)
        self.assertEqual(obs_next.shape, (2, specs.OBSERVATION_DIM))
        self.assertTrue(np.all(np.isfinite(obs_next)))
        self.assertEqual(rewards.shape, (2,))
        self.assertEqual(dones.shape, (2,))
        self.assertFalse(np.any(dones))
        for info in infos:
            self.assertEqual(info["step"], 1)
            self.assertEqual(info["reason"], "running")
            self.assertFalse(info["TimeLimit.truncated"])
            self.assertFalse(info["grasp_valid"])
            self.assertTrue(np.isfinite(info["cube_height"]))
            self.assertIn("pregrasp_reached", info)
            self.assertGreaterEqual(info["pregrasp_hold_steps"], 0)
            self.assertTrue(np.isfinite(info["pregrasp_angle_deg"]))
            self.assertTrue(np.isfinite(info["pregrasp_distance"]))
            self.assertIn("stable", info)
            self.assertGreaterEqual(info["grasp_hold_steps"], 0)
            self.assertTrue(np.isfinite(info["cube_lift"]))
            self.assertAlmostEqual(info["cube_lift"], 0.0, delta=1e-4)
            self.assertTrue(np.isfinite(info["finger_closure"]))
            self.assertGreaterEqual(info["finger_closure"], 0.0)
            self.assertLessEqual(info["finger_closure"], 1.0)
            self.assertNotIn("terminal_observation", info)
            self.assertEqual(
                set(info["reward_terms"]),
                {"approach", "smooth_penalty", "collision_penalty"},
            )

        rng = np.random.default_rng(123)
        self.step(rng.uniform(-1.0, 1.0, (2, specs.ACTION_DIM)).astype(np.float32))
        frozen_dof_ids = [env.scene.robot_dof_names.index(name) for name in env.frozen_joints]
        np.testing.assert_allclose(env._q_targets[:, frozen_dof_ids], 0.0, atol=1e-7)
        reset_obs = env.reset()
        np.testing.assert_allclose(reset_obs, obs, atol=1e-5)

    def test_step_validation_and_pairwise_contacts(self):
        env = self.env
        with self.assertRaises(RuntimeError):
            env.step_wait()
        with self.assertRaises(ValueError):
            env.step_async(np.zeros((2, specs.ACTION_DIM - 1), dtype=np.float32))
        with self.assertRaises(ValueError):
            env.step_async(np.full((2, specs.ACTION_DIM), np.nan, dtype=np.float32))

        zeros = np.zeros((2, specs.ACTION_DIM), dtype=np.float32)
        for _ in range(10):
            _, _, dones, infos = self.step(zeros)
            self.assertFalse(np.any(dones))
            self.assertFalse(any(info["severe_collision"] for info in infos))

        contacts = env.scene.gym.get_env_rigid_contacts(env.scene.envs[0])
        self.assertGreater(len(contacts), 0)
        nonzero_pairs = set()
        for contact in contacts:
            if abs(float(contact["lambda"])) > 1e-8:
                pair = tuple(sorted((int(contact["body0"]), int(contact["body1"]))))
                nonzero_pairs.add(pair)
        expected_pair = tuple(
            sorted((env.scene.cube_local_body_index, env.scene.table_local_body_index))
        )
        self.assertIn(expected_pair, nonzero_pairs)

    def test_timeout_truncates_and_auto_resets(self):
        env = self.env
        initial_obs = env.reset()
        zeros = np.zeros((2, specs.ACTION_DIM), dtype=np.float32)
        for step in range(1, specs.MAX_EPISODE_STEPS):
            _, _, dones, infos = self.step(zeros)
            self.assertFalse(
                np.any(dones),
                msg=f"unexpected termination at step {step}: {[i['reason'] for i in infos]}",
            )

        obs, rewards, dones, infos = self.step(zeros)
        self.assertTrue(np.all(dones))
        self.assertEqual(rewards.shape, (2,))
        for info in infos:
            self.assertEqual(info["reason"], "timeout")
            self.assertTrue(info["TimeLimit.truncated"])
            self.assertEqual(info["terminal_observation"].shape, (specs.OBSERVATION_DIM,))
        np.testing.assert_allclose(obs, initial_obs, atol=1e-5)

        _, _, next_dones, next_infos = self.step(zeros)
        self.assertFalse(np.any(next_dones))
        self.assertEqual(next_infos[0]["step"], 1)
        self.assertEqual(next_infos[0]["reason"], "running")
        self.assertFalse(next_infos[0]["TimeLimit.truncated"])


@unittest.skipUnless(HAS_ISAAC, "Isaac Gym with CUDA and Stable-Baselines3 is not available")
class IsaacVecEnvSizeRandomizationIntegrationTest(unittest.TestCase):
    def test_cube_size_scale_height_mass_and_inertia_are_consistent(self):
        env = IsaacVecEnv(
            ENV_GRASP_CONFIG,
            REWARD_GRASP_CONFIG,
            num_envs=4,
            num_envs_per_row=4,
            seed=7,
        )
        try:
            env.reset()
            edges = env.cube_edge_lengths
            initial_poses = env.cube_initial_poses
            self.assertEqual(edges.shape, (4,))
            self.assertTrue(np.all(edges >= 0.045 - 1e-6))
            self.assertTrue(np.all(edges <= 0.055 + 1e-6))
            self.assertAlmostEqual(env._table_top_z, 0.8, places=6)
            self.assertAlmostEqual(env._cube_rest_clearance, 0.002, places=6)
            expected_z = env._table_top_z + 0.5 * edges + env._cube_rest_clearance
            np.testing.assert_allclose(initial_poses[:, 2], expected_z, atol=1e-6)

            raw_state = env._gather_raw_state()
            expected_half = np.repeat((0.5 * edges)[:, None], 3, axis=1)
            np.testing.assert_allclose(raw_state.cube_half_extents, expected_half, atol=1e-9)
            masses = env.cube_masses
            for index in range(4):
                scale = env._gym.get_actor_scale(
                    env.scene.envs[index], env.scene.cube_actors[index]
                )
                self.assertAlmostEqual(
                    scale, edges[index] / env._nominal_cube_edge_length, places=6
                )
                props = env._gym.get_actor_rigid_body_properties(
                    env.scene.envs[index], env.scene.cube_actors[index]
                )[0]
                self.assertAlmostEqual(props.mass, masses[index], places=6)
                inertia = props.inertia
                expected_inertia = masses[index] * edges[index] ** 2 / 6.0
                for component in (inertia.x.x, inertia.y.y, inertia.z.z):
                    self.assertAlmostEqual(component, expected_inertia, places=9)

            before = raw_state.cube_positions.copy()
            env.step_async(np.zeros((4, env.action_space.shape[0]), dtype=np.float32))
            _, rewards, dones, infos = env.step_wait()
            after = env._gather_raw_state()
            self.assertFalse(np.any(dones))
            self.assertTrue(np.all(np.isfinite(rewards)))
            np.testing.assert_allclose(
                after.cube_positions[:, 2] - before[:, 2], 0.0, atol=1e-4
            )
            for index, info in enumerate(infos):
                self.assertAlmostEqual(
                    info["cube_edge_length"], edges[index], places=6
                )
                self.assertAlmostEqual(
                    info["cube_initial_z"], initial_poses[index, 2], places=6
                )
                self.assertAlmostEqual(info["cube_lift"], 0.0, delta=1e-4)
        finally:
            env.close()


if __name__ == "__main__":
    unittest.main()