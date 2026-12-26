#!/usr/bin/env python3
"""Render the initial Isaac Gym pose using URDF collision meshes and exported body states."""

from __future__ import annotations

import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
import trimesh


BASE_DIR = Path(__file__).resolve().parent
ROOT_DIR = BASE_DIR.parent
REPORT_PATH = BASE_DIR / "smoke_report.json"
CONFIG_PATH = BASE_DIR / "smoke_config.json"
URDF_PATH = ROOT_DIR / "URDF" / "ur5_hw_description" / "urdf" / "ur5_hw.urdf"
OUTPUT_PATH = BASE_DIR / "initial_pose.png"


def quat_xyzw_to_matrix(q):
    x, y, z, w = q
    n = x * x + y * y + z * z + w * w
    s = 2.0 / n if n > 0.0 else 0.0
    return np.array([
        [1.0 - s * (y * y + z * z), s * (x * y - z * w), s * (x * z + y * w)],
        [s * (x * y + z * w), 1.0 - s * (x * x + z * z), s * (y * z - x * w)],
        [s * (x * z - y * w), s * (y * z + x * w), 1.0 - s * (x * x + y * y)],
    ])


def rpy_to_matrix(rpy):
    r, p, y = rpy
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return rz @ ry @ rx


def parse_vec(text, default):
    if text is None:
        return np.asarray(default, dtype=float)
    return np.asarray([float(v) for v in text.split()], dtype=float)


def transform_matrix(position, quaternion):
    matrix = np.eye(4)
    matrix[:3, :3] = quat_xyzw_to_matrix(quaternion)
    matrix[:3, 3] = position
    return matrix


def apply_matrix(vertices, matrix):
    return vertices @ matrix[:3, :3].T + matrix[:3, 3]


def load_robot_meshes(report):
    link_poses = report["initial_pose"]["robot_link_poses"]
    root = ET.parse(URDF_PATH).getroot()
    meshes = []
    for link in root.findall("link"):
        name = link.get("name")
        pose = link_poses.get(name)
        if pose is None:
            continue
        world = transform_matrix(np.asarray(pose["position"], dtype=float), np.asarray(pose["quaternion"], dtype=float))
        for collision in link.findall("collision"):
            mesh_node = collision.find("geometry/mesh")
            if mesh_node is None:
                continue
            filename = mesh_node.get("filename")
            mesh_path = (URDF_PATH.parent / filename).resolve()
            mesh = trimesh.load(mesh_path, force="mesh", process=False)
            if name.startswith("hw_") and len(mesh.faces) > 500:
                try:
                    mesh = mesh.simplify_quadric_decimation(500)
                except Exception:
                    pass
            origin = collision.find("origin")
            xyz = parse_vec(origin.get("xyz") if origin is not None else None, [0, 0, 0])
            rpy = parse_vec(origin.get("rpy") if origin is not None else None, [0, 0, 0])
            local = np.eye(4)
            local[:3, :3] = rpy_to_matrix(rpy)
            local[:3, 3] = xyz
            vertices = apply_matrix(np.asarray(mesh.vertices, dtype=float), world @ local)
            meshes.append((name, vertices, np.asarray(mesh.faces, dtype=int)))
    return meshes


def add_poly(ax, vertices, faces, color, alpha=1.0, zorder=1):
    collection = Poly3DCollection(vertices[faces], alpha=alpha, facecolor=color, edgecolor="none", linewidths=0.0, zorder=zorder)
    ax.add_collection3d(collection)


def add_box(ax, center, size, color, alpha=1.0):
    mesh = trimesh.creation.box(extents=size)
    vertices = np.asarray(mesh.vertices) + np.asarray(center)
    add_poly(ax, vertices, np.asarray(mesh.faces), color, alpha)


def setup_axes(ax, xlim, ylim, zlim, title, elev, azim):
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_zlim(*zlim)
    ax.set_box_aspect((xlim[1] - xlim[0], ylim[1] - ylim[0], zlim[1] - zlim[0]))
    ax.view_init(elev=elev, azim=azim)
    ax.set_title(title, fontsize=11)
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.grid(False)


def draw_scene(ax, robot_meshes, report, cfg, xlim, ylim, zlim, title, elev, azim, show_markers=True):
    setup_axes(ax, xlim, ylim, zlim, title, elev, azim)
    add_box(ax, tuple(cfg["table"]["center_xyz"]), tuple(cfg["table"]["size_xyz"]), (0.92, 0.94, 0.97, 0.45), alpha=0.45)
    for sx in (-0.62, 0.62):
        for sy in (-0.92, 0.92):
            add_box(ax, (sx, sy, 0.375), (0.08, 0.08, 0.75), (0.55, 0.58, 0.62, 0.9), alpha=0.9)
    for name, vertices, faces in robot_meshes:
        if name.startswith("hw_"):
            color = (0.22, 0.52, 0.72, 1.0)
        elif "base" in name:
            color = (0.22, 0.24, 0.28, 1.0)
        elif "wrist" in name or "flange" in name:
            color = (0.42, 0.62, 0.80, 1.0)
        else:
            color = (0.72, 0.75, 0.79, 1.0)
        add_poly(ax, vertices, faces, color, alpha=1.0)
    cube_pos = np.asarray(cfg["cube"]["center_xyz"], dtype=float)
    add_box(ax, cube_pos, (0.05, 0.05, 0.05), (0.90, 0.16, 0.16, 1.0), alpha=1.0)
    if show_markers:
        palm = np.asarray(report["initial_pose"]["palm_reference_world"], dtype=float)
        normal = np.asarray(report["initial_pose"]["palm_normal_world"], dtype=float)
        ax.scatter([palm[0]], [palm[1]], [palm[2]], c="#ff00ff", s=35, label="palm center")
        ax.quiver(palm[0], palm[1], palm[2], normal[0] * 0.18, normal[1] * 0.18, normal[2] * 0.18, color="#ff00ff", linewidth=2.0)
        ax.text(palm[0], palm[1], palm[2] + 0.035, "palm normal", color="#ff00ff", fontsize=8)
        sensor_points = []
        for sx in np.linspace(0, 1, 2):
            sensor_points.append(palm + normal * 0.02)
        ax.scatter([cube_pos[0]], [cube_pos[1]], [cube_pos[2]], c="#ff0000", s=25)


def main():
    report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    robot_meshes = load_robot_meshes(report)
    fig = plt.figure(figsize=(18, 6), dpi=160)
    ax1 = fig.add_subplot(1, 3, 1, projection="3d")
    ax2 = fig.add_subplot(1, 3, 2, projection="3d")
    ax3 = fig.add_subplot(1, 3, 3, projection="3d")
    draw_scene(ax1, robot_meshes, report, cfg, (-1.05, 0.85), (-1.10, 1.10), (0.0, 1.40), "Scene overview", 26, -58)
    draw_scene(ax2, robot_meshes, report, cfg, (-1.05, 0.85), (-1.10, 1.10), (0.0, 1.40), "Top view (X-Y)", 90, -90)
    draw_scene(ax3, robot_meshes, report, cfg, (-1.05, 0.45), (-0.35, 0.35), (0.75, 1.35), "Robot / hand close-up", 24, -58)
    fig.suptitle("Initial pose from Isaac Gym state (1 physics step); palm normal shown in magenta", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(OUTPUT_PATH, bbox_inches="tight")
    plt.close(fig)
    print("rendered", OUTPUT_PATH)


if __name__ == "__main__":
    main()