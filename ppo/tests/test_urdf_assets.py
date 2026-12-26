import json
import math
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HW_URDF = ROOT / "URDF" / "hw_description" / "urdf" / "hw.urdf"
COMBINED_URDF = ROOT / "URDF" / "ur5_hw_description" / "urdf" / "ur5_hw.urdf"
ACTION_JSON = ROOT / "URDF" / "ur5_hw_description" / "config" / "action_space.json"


class UrdfAssetTest(unittest.TestCase):
    @staticmethod
    def joint_map(path):
        root = ET.parse(path).getroot()
        return {joint.get("name"): joint for joint in root.findall("joint")}

    @staticmethod
    def axis(joint):
        return tuple(float(value) for value in joint.find("axis").get("xyz").split())

    @staticmethod
    def limits(joint):
        limit = joint.find("limit")
        return float(limit.get("lower")), float(limit.get("upper"))

    def check_hand_axes_and_ranges(self, path):
        joints = self.joint_map(path)
        for index in range(1, 13):
            joint = joints[f"joint{index}"]
            self.assertEqual(self.axis(joint), (0.0, 1.0, 0.0), f"joint{index} axis")
            lower, upper = self.limits(joint)
            self.assertAlmostEqual(lower, 0.0)
            self.assertAlmostEqual(upper, 1.2)
        for name in ("joint14", "joint15", "joint16"):
            joint = joints[name]
            self.assertEqual(self.axis(joint), (0.0, -1.0, 0.0), f"{name} axis")
            lower, upper = self.limits(joint)
            self.assertAlmostEqual(lower, 0.0)
            self.assertAlmostEqual(upper, 1.2)
        joint13 = joints["joint13"]
        self.assertEqual(self.axis(joint13), (0.0, 0.0, 1.0))
        self.assertEqual(self.limits(joint13), (-0.6, 0.6))
        # Wrist joints keep their existing limits and axes.
        expected_wrist = {
            "joint17": ((0.0, 0.0, -1.0), (-2.0, 2.0)),
            "joint18": ((-1.0, 0.0, 0.0), (-0.6, 0.6)),
            "joint19": ((0.0, 1.0, 0.0), (-1.2, 1.2)),
        }
        for name, (axis, limits) in expected_wrist.items():
            self.assertEqual(self.axis(joints[name]), axis)
            self.assertEqual(self.limits(joints[name]), limits)

    def test_hand_urdf_axes_and_ranges(self):
        self.check_hand_axes_and_ranges(HW_URDF)

    def test_combined_urdf_axes_and_ranges(self):
        self.check_hand_axes_and_ranges(COMBINED_URDF)

    def test_action_space_matches_hand_limits(self):
        data = json.loads(ACTION_JSON.read_text(encoding="utf-8"))
        actions = {item["joint"]: item for item in data["actions"]}
        expected = {
            "joint4": (0.0, 1.2),
            "joint3": (0.0, 1.2),
            "joint14": (0.0, 1.2),
            "joint13": (-0.6, 0.6),
        }
        for name, (lower, upper) in expected.items():
            item = actions[name]
            self.assertAlmostEqual(float(item["lower"]), lower)
            self.assertAlmostEqual(float(item["upper"]), upper)
            self.assertAlmostEqual(float(item["delta_q_max"]), 0.05)
        # Wrist action limits remain unchanged.
        for name in ("joint17", "joint18", "joint19"):
            self.assertAlmostEqual(float(actions[name]["delta_q_max"]), 0.031415926535898)
        self.assertAlmostEqual(float(actions["joint17"]["lower"]), -2.0)
        self.assertAlmostEqual(float(actions["joint17"]["upper"]), 2.0)
        self.assertAlmostEqual(float(actions["joint18"]["lower"]), -0.6)
        self.assertAlmostEqual(float(actions["joint18"]["upper"]), 0.6)
        self.assertAlmostEqual(float(actions["joint19"]["lower"]), -1.2)
        self.assertAlmostEqual(float(actions["joint19"]["upper"]), 1.2)


if __name__ == "__main__":
    unittest.main()