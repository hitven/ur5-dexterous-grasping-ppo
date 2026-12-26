import unittest
from dataclasses import replace
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from grasp_rl import specs
from grasp_rl.envs.scene_builder import (
    ControllerConfig,
    CubeConfig,
    JointGainConfig,
    SHAPE_FILTER_ARM,
    SHAPE_FILTER_BASE,
    SHAPE_FILTER_CUBE,
    SHAPE_FILTER_HAND,
    SHAPE_FILTER_TABLE,
    SceneConfig,
    TableConfig,
    build_scene,
    classify_robot_body,
    collision_filters_overlap,
    controller_group_name,
    robot_body_collision_filter,
    robot_body_friction,
)


ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "ppo" / "configs" / "env_stage1.json"
URDF_PATH = ROOT / "URDF" / "ur5_hw_description" / "urdf" / "ur5_hw.urdf"

HAS_ISAAC = False
try:
    from isaacgym import gymapi, gymtorch
    import torch

    HAS_ISAAC = bool(torch.cuda.is_available())
except Exception:
    gymapi = None
    gymtorch = None


def load_urdf_links_and_dofs():
    root = ET.parse(URDF_PATH).getroot()
    links = [link.get("name") for link in root.findall("link")]
    dofs = [
        joint.get("name")
        for joint in root.findall("joint")
        if joint.get("type") in ("revolute", "continuous")
    ]
    return links, dofs


class SceneBuilderUnitTest(unittest.TestCase):
    def setUp(self):
        self.config = SceneConfig.from_json(CONFIG_PATH)

    def test_stage1_config_matches_frozen_scene_contract(self):
        cfg = self.config
        self.assertTrue(cfg.urdf_path.is_file())
        self.assertEqual(cfg.num_envs, 1)
        self.assertEqual(cfg.num_envs_per_row, 1)
        self.assertAlmostEqual(cfg.sim_dt, specs.SIM_DT, places=12)
        self.assertEqual(cfg.table.size_xyz, (1.4, 2.0, 0.05))
        self.assertEqual(cfg.table.center_xyz, (0.0, 0.0, 0.775))
        table_top = cfg.table.center_xyz[2] + 0.5 * cfg.table.size_xyz[2]
        self.assertAlmostEqual(table_top, 0.8, places=9)
        self.assertEqual(cfg.cube.size_xyz, (0.05, 0.05, 0.05))
        self.assertAlmostEqual(cfg.cube.mass, 0.05, places=9)
        self.assertEqual(cfg.cube.initial_position_xyz, (0.25, 0.0, 0.827))
        self.assertAlmostEqual(
            cfg.cube.initial_position_xyz[2] - 0.025 - table_top, 0.002, places=9
        )
        self.assertEqual(cfg.robot_position_xyz, (-0.4, 0.0, 0.8))
        self.assertEqual(cfg.robot_quaternion_xyzw, (0.0, 0.0, 1.0, 0.0))
        self.assertEqual(list(cfg.initial_q_dict), list(specs.FULL_ACTION_JOINTS))
        self.assertAlmostEqual(cfg.initial_q_dict["shoulder_lift_joint"], -1.5708)
        self.assertAlmostEqual(cfg.controller.for_joint("joint1").stiffness, 40.0)
        self.assertAlmostEqual(cfg.controller.arm_xyz.stiffness, 2400.0)
        self.assertAlmostEqual(cfg.controller.arm_wrist.damping, 40.0 * np.sqrt(2.0), places=9)
        self.assertAlmostEqual(cfg.controller.for_joint("joint3").velocity, 5.0)

    def test_urdf_bodies_and_dofs_are_fully_classified(self):
        links, dofs = load_urdf_links_and_dofs()
        self.assertEqual(len(links), 34)
        self.assertEqual(len(dofs), 25)
        body_classes = {classify_robot_body(name) for name in links}
        self.assertEqual(body_classes, {"base", "arm", "hand"})
        for link in links:
            filter_value = robot_body_collision_filter(link)
            body_class = classify_robot_body(link)
            if body_class == "hand":
                self.assertEqual(filter_value, SHAPE_FILTER_HAND)
                self.assertAlmostEqual(robot_body_friction(link), 1.0)
            elif body_class == "arm":
                self.assertEqual(filter_value, SHAPE_FILTER_ARM)
                self.assertAlmostEqual(robot_body_friction(link), 0.5)
            else:
                self.assertEqual(filter_value, SHAPE_FILTER_BASE)
                self.assertAlmostEqual(robot_body_friction(link), 0.5)
        groups = {controller_group_name(name) for name in dofs}
        self.assertEqual(groups, {"arm_xyz", "arm_wrist", "wrist_module", "finger"})
        self.assertEqual(controller_group_name("shoulder_pan_joint"), "arm_xyz")
        self.assertEqual(controller_group_name("wrist_3_joint"), "arm_wrist")
        self.assertEqual(controller_group_name("joint18"), "wrist_module")
        self.assertEqual(controller_group_name("joint12"), "finger")

    def test_collision_filter_mask_contract(self):
        blocked = [
            (SHAPE_FILTER_HAND, SHAPE_FILTER_HAND),
            (SHAPE_FILTER_ARM, SHAPE_FILTER_ARM),
            (SHAPE_FILTER_HAND, SHAPE_FILTER_ARM),
            (SHAPE_FILTER_BASE, SHAPE_FILTER_TABLE),
            (SHAPE_FILTER_BASE, SHAPE_FILTER_HAND),
            (SHAPE_FILTER_BASE, SHAPE_FILTER_ARM),
            (SHAPE_FILTER_BASE, SHAPE_FILTER_BASE),
            (SHAPE_FILTER_TABLE, SHAPE_FILTER_TABLE),
        ]
        allowed = [
            (SHAPE_FILTER_HAND, SHAPE_FILTER_TABLE),
            (SHAPE_FILTER_ARM, SHAPE_FILTER_TABLE),
            (SHAPE_FILTER_CUBE, SHAPE_FILTER_HAND),
            (SHAPE_FILTER_CUBE, SHAPE_FILTER_ARM),
            (SHAPE_FILTER_CUBE, SHAPE_FILTER_TABLE),
            (SHAPE_FILTER_CUBE, SHAPE_FILTER_BASE),
            (SHAPE_FILTER_CUBE, SHAPE_FILTER_CUBE),
        ]
        for filter_a, filter_b in blocked:
            self.assertTrue(collision_filters_overlap(filter_a, filter_b))
        for filter_a, filter_b in allowed:
            self.assertFalse(collision_filters_overlap(filter_a, filter_b))

    def test_invalid_config_is_rejected(self):
        with self.assertRaises(ValueError):
            replace(self.config, num_envs=0)
        with self.assertRaises(ValueError):
            replace(self.config, env_lower=(1.0, -1.0, 0.0), env_upper=(0.0, 1.0, 2.0))
        with self.assertRaises(ValueError):
            CubeConfig((0.05, 0.05, 0.05), 0.0, (0.25, 0.0, 0.827), (0.0, 0.0, 0.0, 1.0))
        with self.assertRaises(ValueError):
            TableConfig((0.0, 2.0, 0.05), (0.0, 0.0, 0.775))
        with self.assertRaises(ValueError):
            JointGainConfig(10.0, 1.0, 0.0, 1.0, 0.0)


@unittest.skipUnless(HAS_ISAAC, "Isaac Gym with CUDA is not available")
class SceneBuilderIntegrationTest(unittest.TestCase):
    def test_build_scene_two_envs_headless(self):
        base_config = SceneConfig.from_json(CONFIG_PATH)
        config = replace(base_config, num_envs=2, num_envs_per_row=2)
        scene = build_scene(config)
        try:
            self.assertEqual(scene.num_envs, 2)
            self.assertEqual(len(scene.envs), 2)
            self.assertEqual(scene.num_dofs, 25)
            self.assertEqual(len(scene.robot_body_names), 34)
            self.assertGreater(abs(scene.env_origins[1, 0]) + abs(scene.env_origins[1, 1]), 0.0)
            self.assertEqual(len(set(scene.table_body_indices.tolist())), 2)
            self.assertEqual(len(set(scene.cube_body_indices.tolist())), 2)
            for env_index in range(2):
                self.assertEqual(len(set(scene.robot_body_indices[env_index].tolist())), 34)
            self.assertIn("hw_Link20", scene.robot_local_body_index_by_name)
            self.assertNotEqual(scene.table_local_body_index, scene.cube_local_body_index)

            gym = scene.gym
            env0 = scene.envs[0]
            robot_props = gym.get_actor_rigid_shape_properties(env0, scene.robot_actors[0])
            shape_ranges = gym.get_actor_rigid_body_shape_indices(env0, scene.robot_actors[0])
            for body_index, body_name in enumerate(scene.robot_body_names):
                shape_range = shape_ranges[body_index]
                start = int(shape_range.start)
                stop = start + int(shape_range.count)
                for shape_index in range(start, stop):
                    prop = robot_props[shape_index]
                    self.assertEqual(int(prop.filter), robot_body_collision_filter(body_name))
                    self.assertAlmostEqual(float(prop.friction), robot_body_friction(body_name), places=5)
                    self.assertEqual(float(prop.restitution), 0.0)
                if body_name == "base_link_inertia":
                    self.assertGreater(int(shape_range.count), 0)

            table_props = gym.get_actor_rigid_shape_properties(env0, scene.table_actors[0])
            cube_props = gym.get_actor_rigid_shape_properties(env0, scene.cube_actors[0])
            self.assertEqual(len(table_props), 1)
            self.assertEqual(len(cube_props), 1)
            self.assertEqual(int(table_props[0].filter), SHAPE_FILTER_TABLE)
            self.assertEqual(int(cube_props[0].filter), SHAPE_FILTER_CUBE)
            self.assertAlmostEqual(float(table_props[0].friction), 0.8, places=5)
            self.assertAlmostEqual(float(cube_props[0].friction), 1.0, places=5)

            cube_body_props = gym.get_actor_rigid_body_properties(env0, scene.cube_actors[0])
            self.assertEqual(len(cube_body_props), 1)
            self.assertAlmostEqual(float(cube_body_props[0].mass), 0.05, places=5)

            root_tensor = gymtorch.wrap_tensor(gym.acquire_actor_root_state_tensor(scene.sim)).view(-1, 13)
            dof_tensor = gymtorch.wrap_tensor(gym.acquire_dof_state_tensor(scene.sim)).view(
                scene.num_envs, scene.num_dofs, 2
            )
            for _ in range(90):
                gym.simulate(scene.sim)
                gym.fetch_results(scene.sim, True)
            gym.refresh_actor_root_state_tensor(scene.sim)
            gym.refresh_dof_state_tensor(scene.sim)

            roots = root_tensor.detach().cpu().numpy()
            dofs = dof_tensor.detach().cpu().numpy()
            for env_index in range(2):
                cube_state = roots[scene.cube_actor_indices[env_index]]
                np.testing.assert_allclose(cube_state[0:2], [0.25, 0.0], atol=0.005)
                self.assertGreater(cube_state[2], 0.824)
                self.assertLess(cube_state[2], 0.832)
                np.testing.assert_allclose(dofs[env_index, :, 0], scene.initial_dof_positions, atol=0.08)

            contacts = gym.get_env_rigid_contacts(env0)
            self.assertGreater(len(contacts), 0)
            nonzero_pairs = {
                tuple(sorted((int(contact["body0"]), int(contact["body1"]))))
                for contact in contacts
                if abs(float(contact["lambda"])) > 1e-8
            }
            expected_pair = tuple(sorted((scene.cube_local_body_index, scene.table_local_body_index)))
            self.assertIn(expected_pair, nonzero_pairs)
        finally:
            scene.close()


if __name__ == "__main__":
    unittest.main()