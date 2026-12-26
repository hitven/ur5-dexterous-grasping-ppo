#!/usr/bin/env python3
"""Validate the staged UR5, hand, and combined URDF asset tree."""

from __future__ import annotations

import json
import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
UR5_URDF = ROOT / "ur5_description" / "urdf" / "ur5.urdf"
HW_URDF = ROOT / "hw_description" / "urdf" / "hw.urdf"
COMBINED_URDF = ROOT / "ur5_hw_description" / "urdf" / "ur5_hw.urdf"
ACTION_JSON = ROOT / "ur5_hw_description" / "config" / "action_space.json"
COUPLING_JSON = ROOT / "ur5_hw_description" / "config" / "joint_coupling.json"

EXPECTED_UR5_JOINTS = [
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
]
EXPECTED_ACTION_JOINTS = EXPECTED_UR5_JOINTS + [
    "joint17",
    "joint18",
    "joint19",
    "joint4",
    "joint3",
    "joint14",
    "joint13",
]
EXPECTED_FOUR_FINGER_FLEX_JOINTS = tuple(f"joint{i}" for i in range(1, 13))
EXPECTED_THUMB_FLEX_JOINTS = ("joint14", "joint15", "joint16")
EXPECTED_THUMB_SWING_JOINT = "joint13"

EXPECTED_COUPLING = {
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


def fail(errors: list[str], message: str) -> None:
    errors.append(message)


def parse_urdf(path: Path, errors: list[str]) -> ET.Element | None:
    if not path.is_file():
        fail(errors, f"missing URDF: {path.relative_to(ROOT)}")
        return None
    try:
        return ET.parse(path).getroot()
    except ET.ParseError as exc:
        fail(errors, f"invalid XML {path.relative_to(ROOT)}: {exc}")
        return None


def joint_link(joint: ET.Element, tag: str) -> str | None:
    node = joint.find(tag)
    return node.get("link") if node is not None else None


def check_urdf(root: ET.Element, path: Path, errors: list[str]) -> None:
    links = root.findall("link")
    joints = root.findall("joint")
    link_names = [node.get("name") for node in links]
    joint_names = [node.get("name") for node in joints]

    for label, names in (("link", link_names), ("joint", joint_names)):
        seen = set()
        for name in names:
            if not name:
                fail(errors, f"{path.relative_to(ROOT)} has unnamed {label}")
            elif name in seen:
                fail(errors, f"{path.relative_to(ROOT)} duplicate {label}: {name}")
            else:
                seen.add(name)

    link_set = set(link_names)
    for joint in joints:
        parent = joint_link(joint, "parent")
        child = joint_link(joint, "child")
        if parent not in link_set:
            fail(errors, f"{path.relative_to(ROOT)} joint {joint.get('name')} parent missing: {parent}")
        if child not in link_set:
            fail(errors, f"{path.relative_to(ROOT)} joint {joint.get('name')} child missing: {child}")

    for mesh in root.findall(".//mesh"):
        filename = mesh.get("filename", "")
        if not filename:
            fail(errors, f"{path.relative_to(ROOT)} has empty mesh filename")
            continue
        if filename.startswith("package://") or filename.startswith("file://"):
            fail(errors, f"{path.relative_to(ROOT)} still has non-relative mesh path: {filename}")
            continue
        mesh_path = (path.parent / filename).resolve()
        if not mesh_path.is_file():
            fail(errors, f"{path.relative_to(ROOT)} missing mesh: {filename}")


def check_action_contract(combined: ET.Element, errors: list[str]) -> None:
    if not ACTION_JSON.is_file():
        fail(errors, f"missing action contract: {ACTION_JSON.relative_to(ROOT)}")
        return
    data = json.loads(ACTION_JSON.read_text(encoding="utf-8"))
    actions = data.get("actions", [])
    joints = [item.get("joint") for item in actions]
    if joints != EXPECTED_ACTION_JOINTS:
        fail(errors, f"action order mismatch: {joints}")

    combined_joints = {node.get("name"): node for node in combined.findall("joint")}
    for item in actions:
        joint_name = item["joint"]
        joint = combined_joints.get(joint_name)
        if joint is None:
            fail(errors, f"action joint missing from combined URDF: {joint_name}")
            continue
        limit = joint.find("limit")
        if limit is None:
            fail(errors, f"joint {joint_name} has no limit")
            continue
        lower = float(limit.get("lower"))
        upper = float(limit.get("upper"))
        if not math.isclose(lower, float(item["lower"]), abs_tol=1e-9):
            fail(errors, f"joint {joint_name} lower limit mismatch")
        if not math.isclose(upper, float(item["upper"]), abs_tol=1e-9):
            fail(errors, f"joint {joint_name} upper limit mismatch")
        if float(item["delta_q_max"]) <= 0.0:
            fail(errors, f"joint {joint_name} delta_q_max must be positive")


def check_hand_axes_and_limits(root: ET.Element, path: Path, errors: list[str]) -> None:
    joint_map = {node.get("name"): node for node in root.findall("joint")}

    def check_joint(name: str, expected_axis, expected_lower: float, expected_upper: float) -> None:
        joint = joint_map.get(name)
        if joint is None:
            fail(errors, f"{path.relative_to(ROOT)} missing hand joint: {name}")
            return
        axis = joint.find("axis")
        limit = joint.find("limit")
        if axis is None or limit is None:
            fail(errors, f"{path.relative_to(ROOT)} joint {name} missing axis/limit")
            return
        axis_value = tuple(float(value) for value in axis.get("xyz", "0 0 0").split())
        if axis_value != tuple(float(value) for value in expected_axis):
            fail(errors, f"{path.relative_to(ROOT)} joint {name} axis {axis_value} != {expected_axis}")
        lower = float(limit.get("lower"))
        upper = float(limit.get("upper"))
        if not (math.isclose(lower, expected_lower, abs_tol=1e-9) and math.isclose(upper, expected_upper, abs_tol=1e-9)):
            fail(errors, f"{path.relative_to(ROOT)} joint {name} range [{lower}, {upper}] != [{expected_lower}, {expected_upper}]")

    for name in EXPECTED_FOUR_FINGER_FLEX_JOINTS:
        check_joint(name, (0.0, 1.0, 0.0), 0.0, 1.2)
    for name in EXPECTED_THUMB_FLEX_JOINTS:
        check_joint(name, (0.0, -1.0, 0.0), 0.0, 1.2)
    check_joint(EXPECTED_THUMB_SWING_JOINT, (0.0, 0.0, 1.0), -0.6, 0.6)


def check_coupling(hand: ET.Element, errors: list[str]) -> None:
    if not COUPLING_JSON.is_file():
        fail(errors, f"missing coupling file: {COUPLING_JSON.relative_to(ROOT)}")
        return
    data = json.loads(COUPLING_JSON.read_text(encoding="utf-8"))
    actual = {item["joint"]: item["master"] for item in data.get("couplings", [])}
    if actual != EXPECTED_COUPLING:
        fail(errors, f"coupling mapping mismatch: {actual}")
    joint_map = {node.get("name"): node for node in hand.findall("joint")}
    for child, master in EXPECTED_COUPLING.items():
        joint = joint_map.get(child)
        if joint is None:
            fail(errors, f"coupling child joint missing: {child}")
            continue
        if master not in joint_map:
            fail(errors, f"coupling master joint missing: {master}")
        if joint.find("mimic") is not None:
            fail(errors, f"joint {child} should not use URDF mimic tags")


def main() -> int:
    errors: list[str] = []

    ur5 = parse_urdf(UR5_URDF, errors)
    hand = parse_urdf(HW_URDF, errors)
    combined = parse_urdf(COMBINED_URDF, errors)

    for root, path in ((ur5, UR5_URDF), (hand, HW_URDF), (combined, COMBINED_URDF)):
        if root is not None:
            check_urdf(root, path, errors)

    if hand is not None:
        check_hand_axes_and_limits(hand, HW_URDF, errors)
        check_coupling(hand, errors)

    if combined is not None:
        check_hand_axes_and_limits(combined, COMBINED_URDF, errors)
        check_action_contract(combined, errors)
        check_coupling(combined, errors)
        link_names = {node.get("name") for node in combined.findall("link")}
        joint_names = {node.get("name") for node in combined.findall("joint")}
        for link in ("tool0", "hw_base_link", "hw_Link17", "hw_Link19", "hw_Link20"):
            if link not in link_names:
                fail(errors, f"combined URDF missing link: {link}")
        for joint in EXPECTED_ACTION_JOINTS:
            if joint not in joint_names:
                fail(errors, f"combined URDF missing action joint: {joint}")
        mount = next((j for j in combined.findall("joint") if j.get("name") == "tool0_to_hw_base"), None)
        if mount is None:
            fail(errors, "combined URDF missing tool0_to_hw_base")
        else:
            if mount.get("type") != "fixed":
                fail(errors, "tool0_to_hw_base must be fixed")
            if joint_link(mount, "parent") != "tool0" or joint_link(mount, "child") != "hw_base_link":
                fail(errors, "tool0_to_hw_base parent/child mismatch")
            origin = mount.find("origin")
            if origin is None:
                fail(errors, "tool0_to_hw_base has no origin")
            else:
                rpy = [float(value) for value in origin.get("rpy", "0 0 0").split()]
                expected_rpy = [0.0, 0.0, math.pi / 2.0]
                if len(rpy) != 3 or not all(math.isclose(a, b, abs_tol=1e-9) for a, b in zip(rpy, expected_rpy)):
                    fail(errors, "tool0_to_hw_base rotation must be +90 deg about Z")

    if errors:
        print(f"FAILED: {len(errors)} issue(s)")
        for error in errors:
            print(f"- {error}")
        return 1

    print("PASS: asset tree, mesh paths, action order, limits, coupling, and mount joint are valid")
    print(f"UR5 links/joints: {len(ur5.findall('link'))}/{len(ur5.findall('joint'))}")
    print(f"Hand links/joints: {len(hand.findall('link'))}/{len(hand.findall('joint'))}")
    print(f"Combined links/joints: {len(combined.findall('link'))}/{len(combined.findall('joint'))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
