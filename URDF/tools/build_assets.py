#!/usr/bin/env python3
"""Normalize standalone URDFs and build the combined UR5 + hw asset."""

from __future__ import annotations

import copy
import xml.etree.ElementTree as ET
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
UR5_URDF = ROOT / "ur5_description" / "urdf" / "ur5.urdf"
HW_URDF = ROOT / "hw_description" / "urdf" / "hw.urdf"
COMBINED_URDF = ROOT / "ur5_hw_description" / "urdf" / "ur5_hw.urdf"

MOUNT_JOINT = "tool0_to_hw_base"
MOUNT_XYZ = (0.0, 0.0, 0.03)
MOUNT_RPY = (0.0, 0.0, 1.5707963267948966)

def load(path: Path) -> ET.Element:
    return ET.parse(path).getroot()


def write(path: Path, root: ET.Element) -> None:
    tree = ET.ElementTree(root)
    ET.indent(tree, space="  ")
    tree.write(path, encoding="utf-8", xml_declaration=True)


def replace_mesh_prefix(root: ET.Element, old: str, new: str) -> None:
    for mesh in root.findall(".//mesh"):
        filename = mesh.get("filename", "")
        if filename.startswith(old):
            mesh.set("filename", new + filename[len(old):])


def remove_mimic_joints(root: ET.Element) -> None:
    for joint in root.findall("joint"):
        for mimic in list(joint.findall("mimic")):
            joint.remove(mimic)


def prefix_hand_links(root: ET.Element) -> None:
    link_map = {}
    for link in root.findall("link"):
        old = link.get("name")
        new = "hw_" + old
        link_map[old] = new
        link.set("name", new)
    for joint in root.findall("joint"):
        parent = joint.find("parent")
        child = joint.find("child")
        if parent is not None:
            parent.set("link", link_map[parent.get("link")])
        if child is not None:
            child.set("link", link_map[child.get("link")])


def build_combined(ur5: ET.Element, hand: ET.Element) -> ET.Element:
    combined = ET.Element("robot", {"name": "ur5_hw"})
    ur5_copy = copy.deepcopy(ur5)
    hand_copy = copy.deepcopy(hand)

    replace_mesh_prefix(
        ur5_copy,
        "../meshes/",
        "../../ur5_description/meshes/",
    )
    replace_mesh_prefix(
        hand_copy,
        "../meshes/",
        "../../hw_description/meshes/",
    )
    prefix_hand_links(hand_copy)

    for child in ur5_copy:
        combined.append(copy.deepcopy(child))
    for child in hand_copy:
        combined.append(copy.deepcopy(child))

    mount = ET.SubElement(combined, "joint", {"name": MOUNT_JOINT, "type": "fixed"})
    ET.SubElement(mount, "parent", {"link": "tool0"})
    ET.SubElement(mount, "child", {"link": "hw_base_link"})
    ET.SubElement(
        mount,
        "origin",
        {
            "xyz": " ".join(str(value) for value in MOUNT_XYZ),
            "rpy": " ".join(str(value) for value in MOUNT_RPY),
        },
    )
    return combined


def main() -> None:
    ur5 = load(UR5_URDF)
    hand = load(HW_URDF)

    replace_mesh_prefix(ur5, "package://ur_description/meshes/", "../meshes/")
    replace_mesh_prefix(hand, "package://hw/meshes/", "../meshes/")
    remove_mimic_joints(hand)

    write(UR5_URDF, ur5)
    write(HW_URDF, hand)
    write(COMBINED_URDF, build_combined(ur5, hand))

    print(f"Wrote {UR5_URDF.relative_to(ROOT)}")
    print(f"Wrote {HW_URDF.relative_to(ROOT)}")
    print(f"Wrote {COMBINED_URDF.relative_to(ROOT)}")
    print(f"Mount {MOUNT_JOINT}: tool0 -> hw_base_link xyz={MOUNT_XYZ} rpy={MOUNT_RPY}")


if __name__ == "__main__":
    main()