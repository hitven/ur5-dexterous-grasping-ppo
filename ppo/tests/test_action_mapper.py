import unittest
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from grasp_rl import specs
from grasp_rl.envs.action_mapper import ActionMapper


ROOT = Path(__file__).resolve().parents[2]
ACTION_PATH = ROOT / "URDF" / "ur5_hw_description" / "config" / "action_space.json"
COUPLING_PATH = ROOT / "URDF" / "ur5_hw_description" / "config" / "joint_coupling.json"
URDF_PATH = ROOT / "URDF" / "ur5_hw_description" / "urdf" / "ur5_hw.urdf"


def load_urdf_dofs():
    root = ET.parse(URDF_PATH).getroot()
    names, lower, upper = [], [], []
    for joint in root.findall("joint"):
        if joint.get("type") not in ("revolute", "continuous"):
            continue
        limit = joint.find("limit")
        names.append(joint.get("name"))
        lower.append(float(limit.get("lower")))
        upper.append(float(limit.get("upper")))
    return names, np.asarray(lower), np.asarray(upper)


class ActionMapperTest(unittest.TestCase):
    def setUp(self):
        self.dof_names, self.lower, self.upper = load_urdf_dofs()
        self.mapper = ActionMapper.from_json(
            ACTION_PATH,
            COUPLING_PATH,
            self.dof_names,
            self.lower,
            self.upper,
            frozen_joints=specs.DEFAULT_FROZEN_JOINTS,
        )
        self.index = {name: i for i, name in enumerate(self.dof_names)}

    def test_loads_default_ten_dim_contract(self):
        self.assertEqual(self.mapper.action_dim, 10)
        self.assertEqual(len(self.mapper.action_joints), 10)
        self.assertEqual(self.mapper.frozen_joints, specs.WRIST_MODULE_JOINTS)
        self.assertEqual(len(self.mapper.passive_joints), 12)
        self.assertEqual(self.mapper.num_dofs, 25)
        self.assertAlmostEqual(self.mapper.delta_q_max[0], 0.031415926535898)
        self.assertAlmostEqual(self.mapper.delta_q_max[6], 0.05)

    def test_initialize_applies_frozen_and_explicit_passive_mapping(self):
        target = self.mapper.initialize_targets(
            {
                "shoulder_pan_joint": 0.0,
                "joint17": 1.99,
                "joint3": 0.3,
                "joint4": 0.2,
                "joint14": 0.1,
            }
        )
        self.assertEqual(target.shape, (25,))
        self.assertAlmostEqual(target[self.index["joint17"]], 0.0)
        self.assertAlmostEqual(target[self.index["joint3"]], 0.3)
        for child in ("joint1", "joint5", "joint9", "joint2", "joint6", "joint10", "joint7", "joint11"):
            self.assertAlmostEqual(target[self.index[child]], target[self.index["joint3"]])
        for child in ("joint8", "joint12"):
            self.assertAlmostEqual(target[self.index[child]], target[self.index["joint4"]])
        for child in ("joint15", "joint16"):
            self.assertAlmostEqual(target[self.index[child]], target[self.index["joint14"]])

    def test_zero_action_holds_target(self):
        target = self.mapper.initialize_targets({})
        next_target = self.mapper.update(target, np.zeros(10))
        np.testing.assert_allclose(next_target, target, atol=1e-6)

    def test_positive_action_adds_delta_and_couples_passives(self):
        target = self.mapper.initialize_targets({})
        next_target = self.mapper.update(target, np.ones(10))
        for i, name in enumerate(self.mapper.action_joints):
            self.assertAlmostEqual(
                next_target[self.index[name]], self.mapper.delta_q_max[i], places=6
            )
        for name in specs.WRIST_MODULE_JOINTS:
            self.assertAlmostEqual(next_target[self.index[name]], 0.0)
        for child, master in self.mapper.coupling_pairs:
            self.assertAlmostEqual(
                next_target[self.index[child]], next_target[self.index[master]], places=6
            )

    def test_passive_target_comes_from_master_not_previous_passive(self):
        target = self.mapper.initialize_targets({"joint3": 0.25})
        target[self.index["joint1"]] = 1.5
        next_target = self.mapper.update(target, np.zeros(10))
        self.assertAlmostEqual(next_target[self.index["joint1"]], next_target[self.index["joint3"]])

    def test_frozen_joints_always_lock_to_zero(self):
        target = self.mapper.initialize_targets({})
        target[self.index["joint17"]] = 1.99
        target[self.index["joint18"]] = -0.5
        target[self.index["joint19"]] = 1.0
        next_target = self.mapper.update(target, np.ones(10))
        for name in specs.WRIST_MODULE_JOINTS:
            self.assertAlmostEqual(next_target[self.index[name]], 0.0)

    def test_clips_active_action_and_absolute_limits(self):
        target = self.mapper.initialize_targets({"joint4": 1.15, "joint13": 0.55})
        next_target = self.mapper.update(target, np.full(10, 10.0))
        self.assertAlmostEqual(next_target[self.index["joint4"]], 1.2, places=5)
        self.assertAlmostEqual(next_target[self.index["joint13"]], 0.6, places=5)
        next_low = self.mapper.update(target, np.full(10, -10.0))
        self.assertAlmostEqual(next_low[self.index["joint4"]], 1.15 - self.mapper.delta_q_max[6], places=5)
        self.assertAlmostEqual(next_low[self.index["joint13"]], 0.55 - self.mapper.delta_q_max[9], places=5)
        clipped_high = self.mapper.initialize_targets({"joint3": 5.0})
        self.assertAlmostEqual(clipped_high[self.index["joint3"]], 1.2, places=5)
        self.assertAlmostEqual(clipped_high[self.index["joint1"]], 1.2, places=5)

    def test_full_and_ur5_frozen_modes_can_be_selected(self):
        full = ActionMapper.from_json(
            ACTION_PATH,
            COUPLING_PATH,
            self.dof_names,
            self.lower,
            self.upper,
            frozen_joints=(),
        )
        self.assertEqual(full.action_dim, 13)
        self.assertEqual(full.frozen_joints, ())
        full_target = full.update(full.initialize_targets({}), np.ones(13))
        self.assertAlmostEqual(full_target[self.index["joint17"]], full.delta_q_max[6], places=6)

        wrist_compare = ActionMapper.from_json(
            ACTION_PATH,
            COUPLING_PATH,
            self.dof_names,
            self.lower,
            self.upper,
            frozen_joints=specs.UR5_WRIST_JOINTS,
        )
        self.assertEqual(wrist_compare.action_dim, 10)
        self.assertEqual(wrist_compare.frozen_joints, specs.UR5_WRIST_JOINTS)
        wrist_target = wrist_compare.update(wrist_compare.initialize_targets({}), np.ones(10))
        for name in specs.UR5_WRIST_JOINTS:
            self.assertAlmostEqual(wrist_target[self.index[name]], 0.0)
        self.assertGreater(wrist_target[self.index["joint17"]], 0.0)

    def test_batch_update(self):
        target = self.mapper.initialize_targets({})
        batch_targets = np.stack([target, target], axis=0)
        actions = np.stack([np.zeros(10), np.ones(10)], axis=0)
        next_targets = self.mapper.update(batch_targets, actions)
        self.assertEqual(next_targets.shape, (2, 25))
        np.testing.assert_allclose(next_targets[0], target, atol=1e-6)
        self.assertAlmostEqual(next_targets[1, self.index["joint1"]], next_targets[1, self.index["joint3"]])

    def test_rejects_bad_shapes(self):
        target = self.mapper.initialize_targets({})
        with self.assertRaises(ValueError):
            self.mapper.update(target, np.zeros(9))
        with self.assertRaises(ValueError):
            self.mapper.update(target, np.zeros((2, 10)))


if __name__ == "__main__":
    unittest.main()