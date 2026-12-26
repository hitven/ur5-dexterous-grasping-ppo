#!/usr/bin/env python3
"""Headless deterministic evaluation for saved PPO checkpoints."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from grasp_rl import specs
from grasp_rl.checkpoint import resolve_checkpoint_source, validate_checkpoint_schema
from grasp_rl.envs.isaac_vec_env import IsaacVecEnv


def resolve_eval_configs(checkpoint_dir, env_config_path=None, reward_config_path=None):
    checkpoint_dir = Path(checkpoint_dir).resolve()
    env_path = (
        Path(env_config_path).resolve()
        if env_config_path is not None
        else checkpoint_dir / "env_config.json"
    )
    reward_path = (
        Path(reward_config_path).resolve()
        if reward_config_path is not None
        else checkpoint_dir / "reward_config.json"
    )
    for path in (env_path, reward_path):
        if not path.is_file():
            raise FileNotFoundError(f"evaluation config not found: {path}")
    return env_path, reward_path


def summarize_episodes(episodes) -> dict:
    if not episodes:
        raise ValueError("at least one episode is required")
    return {
        "num_episodes": len(episodes),
        "success_rate": float(np.mean([1.0 if episode["success"] else 0.0 for episode in episodes])),
        "failed_rate": float(np.mean([1.0 if episode["failed"] else 0.0 for episode in episodes])),
        "timeout_rate": float(np.mean([1.0 if episode["timeout"] else 0.0 for episode in episodes])),
        "severe_collision_rate": float(
            np.mean([1.0 if episode["severe_collision"] else 0.0 for episode in episodes])
        ),
        "mean_total_reward": float(np.mean([episode["total_reward"] for episode in episodes])),
        "mean_episode_length": float(np.mean([episode["episode_length"] for episode in episodes])),
        "mean_min_pregrasp_distance": float(
            np.mean([episode["min_pregrasp_distance"] for episode in episodes])
        ),
        "mean_min_pregrasp_angle_deg": float(
            np.mean([episode["min_pregrasp_angle_deg"] for episode in episodes])
        ),
        "mean_max_pregrasp_hold_steps": float(
            np.mean([episode["max_pregrasp_hold_steps"] for episode in episodes])
        ),
        "mean_max_cube_lift": float(
            np.mean([episode["max_cube_lift"] for episode in episodes])
        ),
        "mean_grasp_valid_steps": float(
            np.mean([episode["grasp_valid_steps"] for episode in episodes])
        ),
        "mean_max_grasp_hold_steps": float(
            np.mean([episode["max_grasp_hold_steps"] for episode in episodes])
        ),
        "mean_severe_collision_steps": float(
            np.mean([episode["severe_collision_steps"] for episode in episodes])
        ),
    }


def evaluate_checkpoint(
    checkpoint_path,
    *,
    env_config_path=None,
    reward_config_path=None,
    num_episodes: int = 1,
    device: str = "cpu",
    seed: int = 0,
) -> dict:
    """Evaluate a saved checkpoint deterministically without camera or video."""
    if int(num_episodes) <= 0:
        raise ValueError("num_episodes must be positive")
    checkpoint_dir, model_zip = resolve_checkpoint_source(checkpoint_path)
    schema = validate_checkpoint_schema(checkpoint_dir)
    env_path, reward_path = resolve_eval_configs(
        checkpoint_dir,
        env_config_path=env_config_path,
        reward_config_path=reward_config_path,
    )

    # IsaacVecEnv has already imported Isaac Gym before PPO/PyTorch below.
    from stable_baselines3 import PPO

    env = IsaacVecEnv(
        env_path, reward_path, num_envs=1, num_envs_per_row=1, seed=seed
    )
    try:
        schema = validate_checkpoint_schema(
            checkpoint_dir,
            expected_observation_dim=env.observation_space.shape[0],
            expected_action_dim=env.action_space.shape[0],
        )
        model = PPO.load(str(model_zip), env=env, device=device)
        episodes = []

        for episode_index in range(int(num_episodes)):
            obs = env.reset()
            initial_pose = env.cube_initial_poses[0]
            initial_cube_mass = float(env.cube_masses[0])
            initial_cube_edge_length = float(env.cube_edge_lengths[0])
            initial_yaw_rad = 2.0 * np.arctan2(
                float(initial_pose[5]), float(initial_pose[6])
            )
            if initial_yaw_rad < 0.0:
                initial_yaw_rad += 2.0 * np.pi
            total_reward = 0.0
            reward_terms_total = {}
            min_pregrasp_distance = float("inf")
            min_pregrasp_angle_deg = float("inf")
            max_pregrasp_hold_steps = 0
            max_cube_lift = -float("inf")
            grasp_valid_steps = 0
            index_contact_steps = 0
            max_grasp_hold_steps = 0
            severe_collision_steps = 0
            terminal_info = None

            for _ in range(specs.MAX_EPISODE_STEPS):
                actions, _ = model.predict(obs, deterministic=True)
                env.step_async(np.asarray(actions, dtype=np.float32))
                obs, rewards, dones, infos = env.step_wait()
                info = infos[0]
                total_reward += float(rewards[0])
                min_pregrasp_distance = min(
                    min_pregrasp_distance, float(info["pregrasp_distance"])
                )
                min_pregrasp_angle_deg = min(
                    min_pregrasp_angle_deg, float(info["pregrasp_angle_deg"])
                )
                max_pregrasp_hold_steps = max(
                    max_pregrasp_hold_steps, int(info["pregrasp_hold_steps"])
                )
                max_cube_lift = max(max_cube_lift, float(info["cube_lift"]))
                grasp_valid_steps += int(bool(info["grasp_valid"]))
                index_contact_steps += int(bool(info["index_contact"]))
                max_grasp_hold_steps = max(
                    max_grasp_hold_steps, int(info["grasp_hold_steps"])
                )
                severe_collision_steps += int(bool(info["severe_collision"]))
                for name, value in info["reward_terms"].items():
                    reward_terms_total[name] = reward_terms_total.get(name, 0.0) + float(value)
                if bool(dones[0]):
                    terminal_info = info
                    break

            if terminal_info is None:
                raise RuntimeError("evaluation episode did not terminate within the step limit")

            episodes.append(
                {
                    "episode": episode_index,
                    "initial_cube_x": float(initial_pose[0]),
                    "initial_cube_y": float(initial_pose[1]),
                    "initial_cube_yaw_deg": float(np.degrees(initial_yaw_rad)),
                    "initial_cube_mass": initial_cube_mass,
                    "initial_cube_edge_length": initial_cube_edge_length,
                    "initial_cube_z": float(initial_pose[2]),
                    "success": bool(terminal_info["success"]),
                    "failed": bool(terminal_info["failed"]),
                    "timeout": bool(terminal_info["timeout"]),
                    "reason": str(terminal_info["reason"]),
                    "episode_length": int(terminal_info["step"]),
                    "total_reward": float(total_reward),
                    "min_pregrasp_distance": float(min_pregrasp_distance),
                    "min_pregrasp_angle_deg": float(min_pregrasp_angle_deg),
                    "max_pregrasp_hold_steps": int(max_pregrasp_hold_steps),
                    "final_pregrasp_distance": float(terminal_info["pregrasp_distance"]),
                    "final_pregrasp_angle_deg": float(terminal_info["pregrasp_angle_deg"]),
                    "max_cube_lift": float(max_cube_lift),
                    "grasp_valid_steps": int(grasp_valid_steps),
                    "index_contact_steps": int(index_contact_steps),
                    "index_contact_at_success": bool(
                        terminal_info["success"] and terminal_info["index_contact"]
                    ),
                    "final_index_joint": float(terminal_info["index_joint"]),
                    "max_grasp_hold_steps": int(max_grasp_hold_steps),
                    "severe_collision": bool(severe_collision_steps > 0),
                    "severe_collision_steps": int(severe_collision_steps),
                    "reward_terms": reward_terms_total,
                }
            )

        summary = summarize_episodes(episodes)
        eval_dir = checkpoint_dir / "eval"
        eval_dir.mkdir(parents=True, exist_ok=True)
        metrics_path = eval_dir / "metrics.json"
        payload = {
            "checkpoint_dir": str(checkpoint_dir),
            "model_zip": str(model_zip),
            "schema": schema,
            "deterministic": True,
            "device": str(device),
            "seed": int(seed),
            "created_at": datetime.now(timezone.utc).isoformat(),
            "summary": summary,
            "episodes": episodes,
            "metrics_path": str(metrics_path),
        }
        metrics_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        return payload
    finally:
        env.close()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Headless deterministic evaluation for PPO checkpoints.")
    parser.add_argument("checkpoint", type=Path, help="checkpoint directory or model.zip")
    parser.add_argument("--env-config", type=Path, default=None)
    parser.add_argument("--reward-config", type=Path, default=None)
    parser.add_argument("--num-episodes", type=int, default=1)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    result = evaluate_checkpoint(
        args.checkpoint,
        env_config_path=args.env_config,
        reward_config_path=args.reward_config,
        num_episodes=args.num_episodes,
        device=args.device,
        seed=args.seed,
    )
    summary = result["summary"]
    print(
        "Evaluation finished: "
        f"success_rate={summary['success_rate']:.3f}, "
        f"mean_return={summary['mean_total_reward']:.3f}, "
        f"mean_length={summary['mean_episode_length']:.1f}, "
        f"min_palm_distance={summary['mean_min_pregrasp_distance']:.3f} m, "
        f"min_palm_angle={summary['mean_min_pregrasp_angle_deg']:.1f} deg, "
        f"max_cube_lift={summary['mean_max_cube_lift']:.3f} m, "
        f"grasp_hold={summary['mean_max_grasp_hold_steps']:.1f}"
    )
    print(f"Eval metrics: {result['metrics_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())