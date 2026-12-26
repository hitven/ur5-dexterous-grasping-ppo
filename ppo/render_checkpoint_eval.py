#!/usr/bin/env python3
"""Render deterministic checkpoint evaluations using URDF mesh geometry offline."""

from __future__ import annotations

import argparse
import json
import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

# Keep Isaac Gym before stable-baselines3/PyTorch.
from grasp_rl.envs.isaac_vec_env import IsaacVecEnv
from grasp_rl.geometry import point_to_box_surface_distance
from grasp_rl.quaternion import quat_xyzw_to_matrix


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_URDF = BASE_DIR.parent / "URDF" / "ur5_hw_description" / "urdf" / "ur5_hw.urdf"
DEFAULT_RUN_DIR = BASE_DIR / "artifacts" / "models" / "stage1_ppo_2"


@dataclass(frozen=True)
class CameraSpec:
    position: tuple
    target: tuple
    fov_deg: float = 40.0


WIDE_CAMERA = CameraSpec(position=(1.55, -1.65, 1.55), target=(-0.02, 0.0, 0.96), fov_deg=42.0)
CLOSE_CAMERA = CameraSpec(position=(0.72, -0.72, 1.26), target=(0.20, 0.0, 0.86), fov_deg=36.0)


@dataclass(frozen=True)
class MeshPart:
    link_name: str
    vertices: np.ndarray
    faces: np.ndarray
    color: tuple


@dataclass
class Snapshot:
    step: int
    link_poses: dict
    cube_position: np.ndarray
    cube_quaternion: np.ndarray
    cube_half_extents: np.ndarray
    palm_distance: float
    palm_angle_deg: float
    finger_closure: float
    grasp_valid: bool
    valid_finger_count: int
    reason: str


def rpy_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=np.float64)
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float64)
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return rz @ ry @ rx


def origin_transform(element) -> tuple[np.ndarray, np.ndarray]:
    if element is None:
        return np.zeros(3, dtype=np.float64), np.eye(3, dtype=np.float64)
    xyz_text = element.get("xyz", "0 0 0")
    rpy_text = element.get("rpy", "0 0 0")
    xyz = np.asarray([float(value) for value in xyz_text.split()], dtype=np.float64)
    rpy = [float(value) for value in rpy_text.split()]
    return xyz, rpy_matrix(*rpy)


def link_color(name: str) -> tuple:
    if name in ("base_link_inertia", "shoulder_link", "upper_arm_link", "forearm_link", "wrist_1_link", "wrist_2_link", "wrist_3_link"):
        return (150, 166, 186)
    if name in ("hw_base_link", "hw_Link17", "hw_Link18", "hw_Link19"):
        return (92, 105, 123)
    if name == "hw_Link20":
        return (64, 137, 170)
    if name.endswith(("Link1", "Link5", "Link9")):
        return (112, 181, 130)
    if name.endswith(("Link2", "Link6", "Link10")):
        return (177, 192, 98)
    if name.endswith(("Link3", "Link7", "Link11")):
        return (235, 172, 72)
    if name.endswith(("Link4", "Link8", "Link12")):
        return (241, 132, 80)
    if name.endswith(("Link13", "Link14", "Link15", "Link16")):
        return (210, 96, 136)
    return (165, 170, 180)


def load_urdf_parts(urdf_path: Path) -> list:
    import trimesh

    root = ET.parse(urdf_path).getroot()
    parts = []
    for link in root.findall("link"):
        name = link.get("name")
        # UR5 visual meshes are DAE (needs pycollada); collision STLs share the
        # same kinematics/origins. Hand meshes are STL visual geometry.
        if name.startswith("hw_"):
            geom_element = link.find("visual")
        else:
            geom_element = link.find("collision")
        if geom_element is None:
            continue
        geometry = geom_element.find("geometry")
        mesh_element = geometry.find("mesh") if geometry is not None else None
        if mesh_element is None:
            continue
        mesh_path = (urdf_path.parent / mesh_element.get("filename")).resolve()
        if not mesh_path.is_file():
            continue
        mesh = trimesh.load(str(mesh_path), force="mesh")
        if isinstance(mesh, trimesh.Scene):
            mesh = mesh.dump(concatenate=True)
        try:
            hull = mesh.convex_hull
            vertices = np.asarray(hull.vertices, dtype=np.float64)
            faces = np.asarray(hull.faces, dtype=np.int64)
        except Exception:
            vertices = np.asarray(mesh.vertices, dtype=np.float64)
            faces = np.asarray(mesh.faces, dtype=np.int64)
        xyz, rotation = origin_transform(geom_element.find("origin"))
        vertices = vertices @ rotation.T + xyz
        parts.append(MeshPart(name, vertices, faces, link_color(name)))
    return parts


def _capture_snapshot(env: IsaacVecEnv, step: int, info=None) -> Snapshot:
    raw = env._gather_raw_state()
    rigid = env._rigid_body_state_flat.view(-1, 13).detach().cpu().numpy()
    link_poses = {}
    for body_index, name in enumerate(env.scene.robot_body_names):
        global_index = int(env.scene.robot_body_indices[0, body_index])
        state = rigid[global_index]
        link_poses[name] = (state[0:3].copy(), state[3:7].copy())

    cube_pos = raw.cube_positions[0].copy()
    cube_quat = raw.cube_quaternions[0].copy()
    cube_half_extents = raw.cube_half_extents[0].copy()
    cube_rotation = quat_xyzw_to_matrix(cube_quat)
    palm_distance = point_to_box_surface_distance(
        raw.palm_positions[0], cube_pos, cube_half_extents, cube_rotation
    )
    to_cube = cube_pos - raw.palm_positions[0]
    norm = float(np.linalg.norm(to_cube))
    if norm > 1e-12:
        cosine = float(np.dot(raw.palm_normals[0], to_cube / norm))
        angle_deg = float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))
    else:
        angle_deg = 180.0

    if info is None:
        closure_q = raw.joint_positions[0, env._finger_closure_action_indices]
        closure_norm = (closure_q - env._finger_closure_lower) / (
            env._finger_closure_upper - env._finger_closure_lower
        )
        finger_closure = float(np.clip(closure_norm, 0.0, 1.0).mean())
        return Snapshot(
            step=step,
            link_poses=link_poses,
            cube_position=cube_pos,
            cube_quaternion=cube_quat,
            cube_half_extents=cube_half_extents,
            palm_distance=float(palm_distance),
            palm_angle_deg=angle_deg,
            finger_closure=finger_closure,
            grasp_valid=False,
            valid_finger_count=0,
            reason="initial",
        )

    return Snapshot(
        step=step,
        link_poses=link_poses,
        cube_position=cube_pos,
        cube_quaternion=cube_quat,
        cube_half_extents=cube_half_extents,
        palm_distance=float(palm_distance),
        palm_angle_deg=angle_deg,
        finger_closure=float(info["finger_closure"]),
        grasp_valid=bool(info["grasp_valid"]),
        valid_finger_count=int(info["valid_finger_count"]),
        reason=str(info["reason"]),
    )


def collect_evaluation(model_path: Path, env: IsaacVecEnv) -> list:
    from stable_baselines3 import PPO

    model = PPO.load(str(model_path), env=env, device="cpu")
    original_reset = env._reset_envs
    obs = env.reset()
    snapshots = [_capture_snapshot(env, 0)]
    env._reset_envs = lambda ids: None  # keep terminal pose for rendering
    try:
        for step in range(1, 241):
            action, _ = model.predict(obs, deterministic=True)
            env.step_async(np.asarray(action, dtype=np.float32))
            obs, _, dones, infos = env.step_wait()
            snapshots.append(_capture_snapshot(env, step, infos[0]))
            if bool(dones[0]):
                break
    finally:
        env._reset_envs = original_reset
    return snapshots


def _camera_vectors(camera: CameraSpec):
    position = np.asarray(camera.position, dtype=np.float64)
    target = np.asarray(camera.target, dtype=np.float64)
    forward = target - position
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, np.array([0.0, 0.0, 1.0]))
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    return position, np.stack([right, up, forward], axis=1)


def _add_mesh(vertices_world, faces, base_color, camera_position, basis, width, height, focal, near):
    v0 = vertices_world[faces[:, 0]]
    v1 = vertices_world[faces[:, 1]]
    v2 = vertices_world[faces[:, 2]]
    normals = np.cross(v1 - v0, v2 - v0)
    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = np.divide(normals, lengths, out=np.zeros_like(normals), where=lengths > 1e-12)
    light = np.array([0.35, -0.55, 0.76], dtype=np.float64)
    light /= np.linalg.norm(light)
    shade = 0.38 + 0.62 * np.abs(normals @ light)
    colors = np.clip(np.asarray(base_color)[None, :] * shade[:, None], 0, 255).astype(np.uint8)

    def to_camera(points):
        return (points - camera_position) @ basis

    p0 = to_camera(v0)
    p1 = to_camera(v1)
    p2 = to_camera(v2)
    z0, z1, z2 = p0[:, 2], p1[:, 2], p2[:, 2]
    mask = (z0 > near) & (z1 > near) & (z2 > near)
    if not np.any(mask):
        return None
    p0, p1, p2 = p0[mask], p1[mask], p2[mask]
    colors = colors[mask]
    x0 = width * 0.5 + focal * p0[:, 0] / p0[:, 2]
    y0 = height * 0.5 - focal * p0[:, 1] / p0[:, 2]
    x1 = width * 0.5 + focal * p1[:, 0] / p1[:, 2]
    y1 = height * 0.5 - focal * p1[:, 1] / p1[:, 2]
    x2 = width * 0.5 + focal * p2[:, 0] / p2[:, 2]
    y2 = height * 0.5 - focal * p2[:, 1] / p2[:, 2]
    points = np.stack(
        [np.stack([x0, y0], axis=1), np.stack([x1, y1], axis=1), np.stack([x2, y2], axis=1)],
        axis=1,
    )
    depths = np.stack([p0[:, 2], p1[:, 2], p2[:, 2]], axis=1)
    return points, depths, colors


def _rasterize_triangles(points, depths, colors, width, height):
    """Rasterize triangles with a per-pixel Z-buffer instead of centroid sorting."""
    rgb = np.full((height, width, 3), (248, 249, 252), dtype=np.uint8)
    zbuf = np.full((height, width), np.inf, dtype=np.float64)
    for tri, z_values, color in zip(points, depths, colors):
        x0, y0 = float(tri[0, 0]), float(tri[0, 1])
        x1, y1 = float(tri[1, 0]), float(tri[1, 1])
        x2, y2 = float(tri[2, 0]), float(tri[2, 1])
        denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(denom) < 1e-12:
            continue
        min_x = max(0, int(math.floor(min(x0, x1, x2))))
        max_x = min(width - 1, int(math.ceil(max(x0, x1, x2))))
        min_y = max(0, int(math.floor(min(y0, y1, y2))))
        max_y = min(height - 1, int(math.ceil(max(y0, y1, y2))))
        if min_x > max_x or min_y > max_y:
            continue
        xs = np.arange(min_x, max_x + 1, dtype=np.float64) + 0.5
        ys = np.arange(min_y, max_y + 1, dtype=np.float64) + 0.5
        xg = xs[None, :]
        yg = ys[:, None]
        w0 = ((y1 - y2) * (xg - x2) + (x2 - x1) * (yg - y2)) / denom
        w1 = ((y2 - y0) * (xg - x2) + (x0 - x2) * (yg - y2)) / denom
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -1e-7) & (w1 >= -1e-7) & (w2 >= -1e-7)
        if not np.any(inside):
            continue
        z0, z1, z2 = float(z_values[0]), float(z_values[1]), float(z_values[2])
        inv_z = w0 / z0 + w1 / z1 + w2 / z2
        z_pix = 1.0 / np.maximum(inv_z, 1e-12)
        sub_rgb = rgb[min_y : max_y + 1, min_x : max_x + 1]
        sub_z = zbuf[min_y : max_y + 1, min_x : max_x + 1]
        visible = inside & (z_pix < sub_z)
        sub_z[visible] = z_pix[visible]
        sub_rgb[visible] = color
    return rgb


def _font(size: int):
    path = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
    try:
        return ImageFont.truetype(str(path), size)
    except Exception:
        return ImageFont.load_default()


def render_snapshot(
    snapshot: Snapshot,
    parts,
    env: IsaacVecEnv,
    camera: CameraSpec,
    width: int,
    height: int,
    title_lines,
    supersample: int = 2,
) -> Image.Image:
    import trimesh

    scale = int(supersample)
    out_w, out_h = width * scale, height * scale

    camera_position, basis = _camera_vectors(camera)
    focal = 0.5 * out_h / math.tan(math.radians(camera.fov_deg) * 0.5)
    near = 0.04

    meshes = []
    for part in parts:
        if part.link_name not in snapshot.link_poses:
            continue
        position, quaternion = snapshot.link_poses[part.link_name]
        rotation = quat_xyzw_to_matrix(quaternion)
        world_vertices = part.vertices @ rotation.T + position
        meshes.append((world_vertices, part.faces, part.color))

    table = env.scene_config.table
    table_mesh = trimesh.creation.box(extents=np.asarray(table.size_xyz, dtype=np.float64))
    table_vertices = np.asarray(table_mesh.vertices) + np.asarray(table.center_xyz)
    meshes.append((table_vertices, np.asarray(table_mesh.faces), (218, 221, 226)))

    cube_mesh = trimesh.creation.box(
        extents=2.0 * np.asarray(snapshot.cube_half_extents, dtype=np.float64)
    )
    cube_rotation = quat_xyzw_to_matrix(snapshot.cube_quaternion)
    cube_vertices = np.asarray(cube_mesh.vertices) @ cube_rotation.T + snapshot.cube_position
    meshes.append((cube_vertices, np.asarray(cube_mesh.faces), (238, 102, 62)))

    depth_parts, point_parts, color_parts = [], [], []
    for vertices, faces, color in meshes:
        result = _add_mesh(
            vertices, faces, color, camera_position, basis, out_w, out_h, focal, near
        )
        if result is None:
            continue
        points, depths, colors = result
        point_parts.append(points)
        depth_parts.append(depths)
        color_parts.append(colors)

    if point_parts:
        rgb = _rasterize_triangles(
            np.concatenate(point_parts, axis=0),
            np.concatenate(depth_parts, axis=0),
            np.concatenate(color_parts, axis=0),
            out_w,
            out_h,
        )
    else:
        rgb = np.full((out_h, out_w, 3), (248, 249, 252), dtype=np.uint8)
    image = Image.fromarray(rgb)
    draw = ImageDraw.Draw(image)

    font = _font(18 * scale)
    line_height = 24 * scale
    text_top = 10 * scale
    left = 12 * scale
    box_width = max(len(line) for line in title_lines) * int(10 * scale) + 24 * scale
    box_height = line_height * len(title_lines) + 10 * scale
    draw.rectangle(
        [left - 4 * scale, text_top - 4 * scale, left + box_width, text_top + box_height],
        fill=(255, 255, 255),
        outline=(200, 205, 215),
      )
    for index, line in enumerate(title_lines):
        draw.text(
            (left, text_top + index * line_height),
            line,
            fill=(25, 30, 42),
            font=font,
        )

    if scale > 1:
        resampling = getattr(Image, "Resampling", Image)
        image = image.resize((width, height), resampling.LANCZOS)
    return image


def make_grid(images, columns: int, output_path: Path, padding: int = 12):
    width, height = images[0].size
    rows = int(math.ceil(len(images) / columns))
    sheet = Image.new(
        "RGB",
        (columns * width + (columns + 1) * padding, rows * height + (rows + 1) * padding),
        (232, 235, 241),
    )
    for index, image in enumerate(images):
        row, col = divmod(index, columns)
        x = padding + col * (width + padding)
        y = padding + row * (height + padding)
        sheet.paste(image, (x, y))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output_path)
    return output_path


def checkpoint_label(path: Path) -> str:
    if path.name == "final":
        return "final"
    if path.name.startswith("step_"):
        value = int(path.name.split("_")[-1])
        if value % 1000 == 0:
            return f"{value // 1000}k"
        return str(value)
    return path.name


def discover_checkpoints(run_dir: Path) -> list:
    checkpoints = []
    ckpt_root = run_dir / "checkpoints"
    if ckpt_root.is_dir():
        checkpoints.extend(
            path for path in sorted(ckpt_root.iterdir()) if (path / "model.zip").is_file()
        )
    final = run_dir / "final"
    if (final / "model.zip").is_file():
        checkpoints.append(final)
    return checkpoints


def select_sequence(snapshots: list) -> list:
    n = len(snapshots) - 1
    if n <= 0:
        return [snapshots[0]]
    if 80 <= n <= 90:
        indices = [0, 20, 35, 45, 55, 65, 75, n]
    else:
        indices = [0] + [int(round(k * n / 7.0)) for k in range(1, 8)]
    indices = sorted({min(max(index, 0), n) for index in indices})
    return [snapshots[index] for index in indices]


def _snapshot_caption(snapshot: Snapshot) -> list:
    return [
        f"step {snapshot.step:03d} | palm_d={snapshot.palm_distance:.3f}m | angle={snapshot.palm_angle_deg:.1f}deg",
        f"closure={snapshot.finger_closure:.2f} | grasp={int(snapshot.grasp_valid)} | {snapshot.reason}",
    ]


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Render checkpoint evaluation poses from URDF meshes.")
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--urdf", type=Path, default=DEFAULT_URDF)
    parser.add_argument("--env-config", type=Path, default=None)
    parser.add_argument("--reward-config", type=Path, default=None)
    parser.add_argument("--checkpoints", nargs="*", default=None)
    parser.add_argument("--tile-width", type=int, default=760)
    parser.add_argument("--tile-height", type=int, default=570)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    run_dir = args.run_dir.resolve()
    out_dir = args.out_dir.resolve() if args.out_dir is not None else (BASE_DIR / "artifacts" / "reports" / "urdf_eval" / run_dir.name).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    env_config = args.env_config.resolve() if args.env_config is not None else (run_dir / "final" / "env_config.json")
    reward_config = args.reward_config.resolve() if args.reward_config is not None else (run_dir / "final" / "reward_config.json")
    if not env_config.is_file():
        env_config = BASE_DIR / "configs" / "env_stage1.json"
    if not reward_config.is_file():
        reward_config = BASE_DIR / "configs" / "reward_stage1.json"

    checkpoints = discover_checkpoints(run_dir)
    if args.checkpoints:
        wanted = set(args.checkpoints)
        checkpoints = [path for path in checkpoints if path.name in wanted or str(path) in wanted]
    if not checkpoints:
        raise RuntimeError(f"no checkpoints found under {run_dir}")

    parts = load_urdf_parts(args.urdf.resolve())
    print(f"loaded {len(parts)} URDF mesh links")
    env = IsaacVecEnv(
        env_config, reward_config, num_envs=1, num_envs_per_row=1, seed=args.seed
    )
    summary = {"run_dir": str(run_dir), "checkpoints": {}}
    closest_wide_images = []
    closest_closeup_images = []
    final_sequences = {}
    try:
        for checkpoint in checkpoints:
            label = checkpoint_label(checkpoint)
            snapshots = collect_evaluation(checkpoint / "model.zip", env)
            closest = min(snapshots, key=lambda item: item.palm_distance)
            terminal = snapshots[-1]
            max_closure = max(item.finger_closure for item in snapshots)
            print(
                f"{label}: terminal={terminal.reason}@{terminal.step}, "
                f"min_palm={closest.palm_distance:.4f}@{closest.step}, "
                f"max_closure={max_closure:.3f}"
            )
            summary["checkpoints"][checkpoint.name] = {
                "label": label,
                "terminal_step": terminal.step,
                "terminal_reason": terminal.reason,
                "closest_step": closest.step,
                "closest_palm_distance": closest.palm_distance,
                "closest_palm_angle_deg": closest.palm_angle_deg,
                "closest_finger_closure": closest.finger_closure,
                "closest_grasp_valid": closest.grasp_valid,
                "terminal_palm_distance": terminal.palm_distance,
                "terminal_finger_closure": terminal.finger_closure,
                "max_finger_closure": max_closure,
            }

            wide_caption = [
                f"{label} | closest approach | step {closest.step:03d}",
                f"palm_d={closest.palm_distance:.3f}m, closure={closest.finger_closure:.2f}, end={terminal.reason}@{terminal.step}",
            ]
            close_caption = [
                f"{label} | closest approach close-up | step {closest.step:03d}",
                f"palm_d={closest.palm_distance:.3f}m, angle={closest.palm_angle_deg:.1f}deg, closure={closest.finger_closure:.2f}",
            ]
            closest_wide = render_snapshot(
                closest, parts, env, WIDE_CAMERA, args.tile_width, args.tile_height, wide_caption
            )
            closest_closeup = render_snapshot(
                closest, parts, env, CLOSE_CAMERA, args.tile_width, args.tile_height, close_caption
            )
            closest_wide_images.append(closest_wide)
            closest_closeup_images.append(closest_closeup)
            checkpoint_dir = out_dir / "checkpoints"
            checkpoint_dir.mkdir(parents=True, exist_ok=True)
            closest_wide.save(checkpoint_dir / f"{label}_closest_wide.png")
            closest_closeup.save(checkpoint_dir / f"{label}_closest_closeup.png")

            if checkpoint.name == "final" or len(checkpoints) == 1:
                final_sequences[checkpoint.name] = snapshots

        make_grid(closest_wide_images, min(3, len(closest_wide_images)), out_dir / "checkpoints_closest_wide.png")
        make_grid(closest_closeup_images, min(3, len(closest_closeup_images)), out_dir / "checkpoints_closest_closeup.png")

        for name, snapshots in final_sequences.items():
            sequence = select_sequence(snapshots)
            wide_images = []
            closeup_images = []
            frame_dir = out_dir / "final_frames"
            frame_dir.mkdir(parents=True, exist_ok=True)
            for snapshot in sequence:
                caption_lines = [
                    f"final | eval step {snapshot.step:03d}",
                    f"palm_d={snapshot.palm_distance:.3f}m, angle={snapshot.palm_angle_deg:.1f}deg, closure={snapshot.finger_closure:.2f}, {snapshot.reason}",
                ]
                wide = render_snapshot(
                    snapshot, parts, env, WIDE_CAMERA, args.tile_width, args.tile_height, caption_lines
                )
                closeup = render_snapshot(
                    snapshot, parts, env, CLOSE_CAMERA, args.tile_width, args.tile_height, caption_lines
                )
                wide_images.append(wide)
                closeup_images.append(closeup)
                closeup.save(frame_dir / f"step_{snapshot.step:03d}_closeup.png")
                wide.save(frame_dir / f"step_{snapshot.step:03d}_wide.png")
            make_grid(wide_images, 4, out_dir / "final_eval_sequence_wide.png")
            make_grid(closeup_images, 4, out_dir / "final_eval_sequence_closeup.png")

            terminal = snapshots[-1]
            terminal_caption = [
                f"final terminal pose | step {terminal.step:03d} | {terminal.reason}",
                f"palm_d={terminal.palm_distance:.3f}m, angle={terminal.palm_angle_deg:.1f}deg, closure={terminal.finger_closure:.2f}, grasp={int(terminal.grasp_valid)}",
            ]
            terminal_image = render_snapshot(
                terminal, parts, env, CLOSE_CAMERA, 1200, 900, terminal_caption, supersample=2
            )
            terminal_image.save(out_dir / "final_terminal_closeup_large.png")
    finally:
        env.close()

    (out_dir / "pose_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"Rendered output: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())