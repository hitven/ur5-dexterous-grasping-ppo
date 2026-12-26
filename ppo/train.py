#!/usr/bin/env python3
"""Train stage-1 PPO on the UR5 wrist-hand Isaac Gym environment."""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from grasp_rl import specs
from grasp_rl.checkpoint import resolve_checkpoint_source, validate_checkpoint_schema
from grasp_rl.envs.isaac_vec_env import IsaacVecEnv


BASE_DIR = Path(__file__).resolve().parent
EVAL_SCRIPT = BASE_DIR / "evaluate.py"
RESUME_PPO_KEYS = (
    "n_steps",
    "batch_size",
    "n_epochs",
    "gamma",
    "gae_lambda",
    "clip_range",
    "clip_range_vf",
    "ent_coef",
    "vf_coef",
    "max_grad_norm",
    "use_sde",
    "sde_sample_freq",
)


def _read_json(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"JSON root must be an object: {path}")
    return data


def _validate_net_arch(net_arch) -> None:
    if not isinstance(net_arch, dict) or set(net_arch) != {"pi", "vf"}:
        raise ValueError("policy.net_arch must contain exactly pi and vf lists")
    for key in ("pi", "vf"):
        layers = net_arch[key]
        if not isinstance(layers, list) or not layers:
            raise ValueError(f"policy.net_arch.{key} must be a non-empty list")
        if any(isinstance(width, bool) or not isinstance(width, int) or width <= 0 for width in layers):
            raise ValueError(f"policy.net_arch.{key} must contain positive integers")


def load_ppo_config(ppo_config_path) -> dict:
    """Load and validate the PPO policy, optimizer, and training configuration."""
    path = Path(ppo_config_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"PPO config not found: {path}")
    raw = _read_json(path)
    if int(raw.get("schema_version", 0)) != 1:
        raise ValueError(f"unsupported PPO config schema: {raw.get('schema_version')}")
    for section in ("policy", "ppo", "training"):
        if not isinstance(raw.get(section), dict):
            raise ValueError(f"PPO config section {section!r} must be an object")

    policy = raw["policy"]
    if policy.get("name", "MlpPolicy") != "MlpPolicy":
        raise ValueError("stage-1 policy.name must be 'MlpPolicy'")
    _validate_net_arch(policy.get("net_arch"))
    if str(policy.get("activation", "tanh")).lower() not in ("tanh", "relu"):
        raise ValueError("policy.activation must be 'tanh' or 'relu'")
    if not isinstance(policy.get("ortho_init", True), bool):
        raise ValueError("policy.ortho_init must be a boolean")
    if not math.isfinite(float(policy.get("log_std_init", -0.5))):
        raise ValueError("policy.log_std_init must be finite")

    ppo = raw["ppo"]
    required_ppo = (
        "learning_rate",
        "n_steps",
        "batch_size",
        "n_epochs",
        "gamma",
        "gae_lambda",
        "clip_range",
        "ent_coef",
        "vf_coef",
        "max_grad_norm",
    )
    missing_ppo = [key for key in required_ppo if key not in ppo]
    if missing_ppo:
        raise ValueError(f"PPO config missing ppo keys: {missing_ppo}")
    if float(ppo["learning_rate"]) <= 0.0:
        raise ValueError("ppo.learning_rate must be positive")
    if int(ppo["n_steps"]) <= 0 or int(ppo["batch_size"]) <= 0 or int(ppo["n_epochs"]) <= 0:
        raise ValueError("ppo.n_steps, batch_size, and n_epochs must be positive")
    if not (0.0 < float(ppo["gamma"]) <= 1.0):
        raise ValueError("ppo.gamma must be in (0, 1]")
    if not (0.0 <= float(ppo["gae_lambda"]) <= 1.0):
        raise ValueError("ppo.gae_lambda must be in [0, 1]")
    if float(ppo["clip_range"]) <= 0.0:
        raise ValueError("ppo.clip_range must be positive")
    if ppo.get("clip_range_vf") is not None and float(ppo["clip_range_vf"]) <= 0.0:
        raise ValueError("ppo.clip_range_vf must be positive or null")
    if float(ppo["ent_coef"]) < 0.0 or float(ppo["vf_coef"]) < 0.0:
        raise ValueError("ppo.ent_coef and vf_coef must be non-negative")
    if float(ppo["max_grad_norm"]) <= 0.0:
        raise ValueError("ppo.max_grad_norm must be positive")
    if ppo.get("target_kl") is not None and float(ppo["target_kl"]) <= 0.0:
        raise ValueError("ppo.target_kl must be positive or null")
    if not isinstance(ppo.get("use_sde", False), bool):
        raise ValueError("ppo.use_sde must be a boolean")
    if int(ppo.get("sde_sample_freq", -1)) < -1:
        raise ValueError("ppo.sde_sample_freq must be >= -1")
    if int(ppo.get("verbose", 1)) < 0:
        raise ValueError("ppo.verbose must be non-negative")
    if not isinstance(ppo.get("device", "auto"), str) or not ppo.get("device", "auto"):
        raise ValueError("ppo.device must be a non-empty string")

    training = raw["training"]
    required_training = (
        "num_envs",
        "num_envs_per_row",
        "total_timesteps",
        "save_freq_timesteps",
        "run_name",
        "model_dir",
        "log_dir",
        "tensorboard",
        "seed",
    )
    missing_training = [key for key in required_training if key not in training]
    if missing_training:
        raise ValueError(f"PPO config missing training keys: {missing_training}")
    if int(training["num_envs"]) <= 0 or int(training["num_envs_per_row"]) <= 0:
        raise ValueError("training.num_envs and num_envs_per_row must be positive")
    if int(training["total_timesteps"]) <= 0:
        raise ValueError("training.total_timesteps must be positive")
    if int(training["save_freq_timesteps"]) < 0:
        raise ValueError("training.save_freq_timesteps must be non-negative")
    if not isinstance(training["run_name"], str) or not training["run_name"].strip():
        raise ValueError("training.run_name must be a non-empty string")
    if not isinstance(training["model_dir"], str) or not training["model_dir"]:
        raise ValueError("training.model_dir must be a non-empty string")
    if not isinstance(training["log_dir"], str) or not training["log_dir"]:
        raise ValueError("training.log_dir must be a non-empty string")
    if not isinstance(training["tensorboard"], bool):
        raise ValueError("training.tensorboard must be a boolean")
    if int(training["seed"]) < 0:
        raise ValueError("training.seed must be non-negative")

    training.setdefault("eval_on_checkpoint", True)
    training.setdefault("eval_episodes", 1)
    training.setdefault("eval_device", "cpu")
    if not isinstance(training["eval_on_checkpoint"], bool):
        raise ValueError("training.eval_on_checkpoint must be a boolean")
    if int(training["eval_episodes"]) <= 0:
        raise ValueError("training.eval_episodes must be positive")
    if not isinstance(training["eval_device"], str) or not training["eval_device"]:
        raise ValueError("training.eval_device must be a non-empty string")

    if int(ppo["batch_size"]) > int(ppo["n_steps"]) * int(training["num_envs"]):
        raise ValueError("ppo.batch_size exceeds n_steps * training.num_envs")
    return raw


def build_policy_kwargs(policy_config: dict) -> dict:
    """Map the confirmed policy config to Stable-Baselines3 policy_kwargs."""
    import torch

    activation_name = str(policy_config.get("activation", "tanh")).lower()
    if activation_name == "tanh":
        activation_fn = torch.nn.Tanh
    elif activation_name == "relu":
        activation_fn = torch.nn.ReLU
    else:
        raise ValueError(f"unsupported activation: {activation_name}")
    net_arch = {
        key: [int(width) for width in policy_config["net_arch"][key]]
        for key in ("pi", "vf")
    }
    return {
        "net_arch": net_arch,
        "activation_fn": activation_fn,
        "ortho_init": bool(policy_config.get("ortho_init", True)),
        "log_std_init": float(policy_config.get("log_std_init", -0.5)),
    }


def apply_resume_learning_rate(model, learning_rate) -> None:
    """Apply the current config learning rate to a resumed PPO model."""
    value = float(learning_rate)
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError("learning_rate must be finite and positive")
    model.learning_rate = value
    if hasattr(model, "_setup_lr_schedule"):
        model._setup_lr_schedule()
    optimizer = getattr(getattr(model, "policy", None), "optimizer", None)
    if optimizer is not None:
        for param_group in optimizer.param_groups:
            param_group["lr"] = value


def validate_resume_ppo_config(saved_config: dict, current_config: dict) -> None:
    """Require exact policy and rollout-critical PPO compatibility on resume."""
    if saved_config.get("policy") != current_config.get("policy"):
        raise ValueError("cannot resume with a different PPO policy configuration")
    saved_ppo = saved_config.get("ppo", {})
    current_ppo = current_config.get("ppo", {})
    mismatches = [
        key
        for key in RESUME_PPO_KEYS
        if saved_ppo.get(key) != current_ppo.get(key)
    ]
    if mismatches:
        raise ValueError(
            f"cannot resume with different PPO hyperparameters: {mismatches}; "
            "use the checkpoint's PPO config or start a new run"
        )


def infer_run_name(checkpoint_dir) -> str:
    path = Path(checkpoint_dir)
    if path.name == "final":
        return path.parent.name
    if path.parent.name == "checkpoints":
        return path.parent.parent.name
    return path.name


def resolve_resume_target(current_timesteps: int, requested_total_timesteps: int) -> int:
    current = int(current_timesteps)
    requested = int(requested_total_timesteps)
    if current < 0 or requested <= 0:
        raise ValueError("timesteps must be non-negative/positive")
    if requested <= current:
        raise ValueError(
            f"resume target total_timesteps={requested} must exceed checkpoint "
            f"num_timesteps={current}; pass a larger --total-timesteps"
        )
    return requested


def run_checkpoint_evaluation(checkpoint_dir, num_episodes: int, device: str) -> int:
    """Run headless evaluation in a separate process to isolate the simulator."""
    command = [
        sys.executable,
        str(EVAL_SCRIPT),
        str(checkpoint_dir),
        "--num-episodes",
        str(int(num_episodes)),
        "--device",
        str(device),
    ]
    completed = subprocess.run(command, check=False)
    if completed.returncode != 0:
        print(
            f"WARNING: headless evaluation failed for {checkpoint_dir} "
            f"(exit code {completed.returncode})"
        )
    return int(completed.returncode)


def _write_relocated_env_config(source_path: Path, out_dir: Path) -> None:
    """Copy env config with asset paths made valid from the checkpoint directory."""
    data = _read_json(Path(source_path))
    assets = data.get("assets")
    if isinstance(assets, dict):
        source_dir = Path(source_path).resolve().parent
        for key, raw_value in list(assets.items()):
            if not isinstance(raw_value, str):
                continue
            resolved = (source_dir / raw_value).resolve()
            try:
                relocated = os.path.relpath(resolved, out_dir)
            except ValueError:
                relocated = str(resolved)
            assets[key] = Path(relocated).as_posix()
    (Path(out_dir) / "env_config.json").write_text(
        json.dumps(data, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def resolve_run_paths(ppo_config: dict, run_name_override=None) -> dict:
    training = ppo_config["training"]
    run_name = str(run_name_override if run_name_override is not None else training["run_name"])

    def output_dir(raw_path: str) -> Path:
        path = Path(raw_path)
        return path if path.is_absolute() else (BASE_DIR / path).resolve()

    model_dir = output_dir(training["model_dir"])
    log_dir = output_dir(training["log_dir"])
    run_dir = model_dir / run_name
    return {
        "run_name": run_name,
        "model_dir": model_dir,
        "log_dir": log_dir,
        "run_dir": run_dir,
        "final_dir": run_dir / "final",
        "checkpoints_dir": run_dir / "checkpoints",
        "tensorboard_log": str(log_dir / "tensorboard") if training["tensorboard"] else None,
    }


def save_checkpoint(
    model,
    checkpoint_dir,
    env_config_path,
    reward_config_path,
    ppo_config_path,
    metadata: dict,
) -> Path:
    """Save model weights, configs, schema marker, and metadata as one bundle."""
    out_dir = Path(checkpoint_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save(str(out_dir / "model.zip"))
    _write_relocated_env_config(Path(env_config_path), out_dir)
    shutil.copyfile(Path(reward_config_path), out_dir / "reward_config.json")
    shutil.copyfile(Path(ppo_config_path), out_dir / "ppo_config.json")

    observation_dim = int(metadata.get("observation_dim", specs.OBSERVATION_DIM))
    action_dim = int(metadata.get("action_dim", specs.ACTION_DIM))
    (out_dir / "schema_version.txt").write_text(
        f"observation_schema={specs.OBSERVATION_SCHEMA_VERSION}\n"
        f"observation_dim={observation_dim}\n"
        f"action_dim={action_dim}\n",
        encoding="utf-8",
    )
    payload = {
        "observation_schema": specs.OBSERVATION_SCHEMA_VERSION,
        "observation_dim": observation_dim,
        "action_dim": action_dim,
        "num_timesteps": int(getattr(model, "num_timesteps", 0)),
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    payload.update(metadata)
    (out_dir / "run_metadata.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return out_dir


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Train stage-1 PPO for UR5 wrist-hand grasping.")
    parser.add_argument("--env-config", type=Path, default=BASE_DIR / "configs" / "env_stage1.json")
    parser.add_argument("--reward-config", type=Path, default=BASE_DIR / "configs" / "reward_stage1.json")
    parser.add_argument("--ppo-config", type=Path, default=BASE_DIR / "configs" / "ppo_stage1.json")
    parser.add_argument(
        "--total-timesteps",
        type=int,
        default=None,
        help="Cumulative target timesteps; when resuming it must exceed checkpoint timesteps.",
    )
    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="Checkpoint directory or model.zip to resume from.",
    )
    parser.add_argument("--num-envs", type=int, default=None)
    parser.add_argument("--num-envs-per-row", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--no-tensorboard", action="store_true")
    return parser.parse_args(argv)


def run_training(args) -> dict:
    env_config_path = Path(args.env_config).resolve()
    reward_config_path = Path(args.reward_config).resolve()
    ppo_config_path = Path(args.ppo_config).resolve()
    for path in (env_config_path, reward_config_path, ppo_config_path):
        if not path.is_file():
            raise FileNotFoundError(f"config not found: {path}")

    ppo_config = load_ppo_config(ppo_config_path)
    policy_config = ppo_config["policy"]
    ppo_config_values = ppo_config["ppo"]
    training = ppo_config["training"]

    resume = args.resume is not None
    resume_dir = None
    resume_model_zip = None
    if resume:
        resume_dir, resume_model_zip = resolve_checkpoint_source(args.resume)
        validate_checkpoint_schema(resume_dir)
        saved_ppo_path = resume_dir / "ppo_config.json"
        if not saved_ppo_path.is_file():
            raise FileNotFoundError(f"checkpoint missing ppo_config.json: {saved_ppo_path}")
        validate_resume_ppo_config(load_ppo_config(saved_ppo_path), ppo_config)

    num_envs = int(args.num_envs if args.num_envs is not None else training["num_envs"])
    if args.num_envs is not None and args.num_envs_per_row is None:
        num_envs_per_row = None
    else:
        num_envs_per_row = (
            args.num_envs_per_row
            if args.num_envs_per_row is not None
            else int(training["num_envs_per_row"])
        )
    if num_envs <= 0:
        raise ValueError("num_envs must be positive")
    if num_envs_per_row is not None and int(num_envs_per_row) <= 0:
        raise ValueError("num_envs_per_row must be positive")

    requested_total_timesteps = int(
        args.total_timesteps if args.total_timesteps is not None else training["total_timesteps"]
    )
    if requested_total_timesteps <= 0:
        raise ValueError("total_timesteps must be positive")
    seed = int(args.seed if args.seed is not None else training["seed"])
    device = str(args.device if args.device is not None else ppo_config_values.get("device", "auto"))
    n_steps = int(ppo_config_values["n_steps"])
    batch_size = int(ppo_config_values["batch_size"])
    if batch_size > n_steps * num_envs:
        raise ValueError(
            f"batch_size={batch_size} exceeds n_steps*num_envs={n_steps * num_envs}; "
            "increase n_steps/num_envs or reduce batch_size"
        )

    if args.run_name is not None:
        run_name = str(args.run_name)
    elif resume:
        run_name = infer_run_name(resume_dir)
    else:
        run_name = str(training["run_name"])
    run_paths = resolve_run_paths(ppo_config, run_name_override=run_name)
    tensorboard_log = None if args.no_tensorboard else run_paths["tensorboard_log"]
    if tensorboard_log:
        Path(tensorboard_log).mkdir(parents=True, exist_ok=True)

    eval_on_checkpoint = bool(training["eval_on_checkpoint"])
    eval_episodes = int(training["eval_episodes"])
    eval_device = str(training["eval_device"])

    # IsaacVecEnv has already loaded Isaac Gym before the SB3/PyTorch imports below.
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.vec_env import VecMonitor

    raw_env = IsaacVecEnv(
        env_config_path,
        reward_config_path,
        num_envs=num_envs,
        num_envs_per_row=num_envs_per_row,
        seed=seed,
    )
    env = VecMonitor(raw_env)
    try:
        if resume:
            validate_checkpoint_schema(
                resume_dir,
                expected_observation_dim=raw_env.observation_space.shape[0],
                expected_action_dim=raw_env.action_space.shape[0],
            )
            model = PPO.load(
                str(resume_model_zip),
                env=env,
                device=device,
                tensorboard_log=tensorboard_log,
            )
            model.verbose = int(ppo_config_values.get("verbose", 1))
            model.target_kl = (
                None
                if ppo_config_values.get("target_kl") is None
                else float(ppo_config_values["target_kl"])
            )
            apply_resume_learning_rate(
                model, ppo_config_values["learning_rate"]
            )
            initial_num_timesteps = int(model.num_timesteps)
            target_total_timesteps = resolve_resume_target(
                initial_num_timesteps, requested_total_timesteps
            )
            additional_timesteps = target_total_timesteps - initial_num_timesteps
            reset_num_timesteps = False
        else:
            policy_kwargs = build_policy_kwargs(policy_config)
            model_kwargs = {
                "policy": policy_config["name"],
                "env": env,
                "policy_kwargs": policy_kwargs,
                "learning_rate": float(ppo_config_values["learning_rate"]),
                "n_steps": n_steps,
                "batch_size": batch_size,
                "n_epochs": int(ppo_config_values["n_epochs"]),
                "gamma": float(ppo_config_values["gamma"]),
                "gae_lambda": float(ppo_config_values["gae_lambda"]),
                "clip_range": float(ppo_config_values["clip_range"]),
                "clip_range_vf": (
                    None
                    if ppo_config_values.get("clip_range_vf") is None
                    else float(ppo_config_values["clip_range_vf"])
                ),
                "ent_coef": float(ppo_config_values["ent_coef"]),
                "vf_coef": float(ppo_config_values["vf_coef"]),
                "max_grad_norm": float(ppo_config_values["max_grad_norm"]),
                "target_kl": (
                    None
                    if ppo_config_values.get("target_kl") is None
                    else float(ppo_config_values["target_kl"])
                ),
                "use_sde": bool(ppo_config_values.get("use_sde", False)),
                "sde_sample_freq": int(ppo_config_values.get("sde_sample_freq", -1)),
                "verbose": int(ppo_config_values.get("verbose", 1)),
                "seed": seed,
                "device": device,
                "tensorboard_log": tensorboard_log,
            }
            model = PPO(**model_kwargs)
            initial_num_timesteps = 0
            target_total_timesteps = requested_total_timesteps
            additional_timesteps = target_total_timesteps
            reset_num_timesteps = True

        metadata = {
            "run_name": run_paths["run_name"],
            "observation_dim": int(raw_env.observation_space.shape[0]),
            "action_dim": int(raw_env.action_space.shape[0]),
            "action_joints": list(raw_env.action_joints),
            "frozen_action_joints": list(raw_env.frozen_joints),
            "num_envs": int(raw_env.scene_config.num_envs),
            "num_envs_per_row": int(raw_env.scene_config.num_envs_per_row),
            "initial_num_timesteps": initial_num_timesteps,
            "total_timesteps_target": target_total_timesteps,
            "additional_timesteps_requested": additional_timesteps,
            "seed": seed,
            "device": str(getattr(model, "device", device)),
            "env_config": str(env_config_path),
            "reward_config": str(reward_config_path),
            "ppo_config": str(ppo_config_path),
        }
        if resume:
            metadata["resumed_from"] = str(resume_dir)
            metadata["resume_model"] = str(resume_model_zip)

        save_freq = int(training["save_freq_timesteps"])

        def save_and_maybe_evaluate(checkpoint_dir):
            saved_dir = save_checkpoint(
                model,
                checkpoint_dir,
                env_config_path,
                reward_config_path,
                ppo_config_path,
                metadata,
            )
            if eval_on_checkpoint:
                run_checkpoint_evaluation(saved_dir, eval_episodes, eval_device)
            return saved_dir

        class BundleCheckpointCallback(BaseCallback):
            def __init__(self):
                super().__init__(verbose=0)
                self._last_saved = initial_num_timesteps

            def _on_step(self) -> bool:
                if save_freq > 0 and self.num_timesteps - self._last_saved >= save_freq:
                    step_dir = run_paths["checkpoints_dir"] / f"step_{self.num_timesteps:09d}"
                    save_and_maybe_evaluate(step_dir)
                    self._last_saved = self.num_timesteps
                return True

        callback = BundleCheckpointCallback() if save_freq > 0 else None
        model.learn(
            total_timesteps=additional_timesteps,
            callback=callback,
            reset_num_timesteps=reset_num_timesteps,
        )
        final_dir = save_and_maybe_evaluate(run_paths["final_dir"])
    finally:
        env.close()

    print(f"Training finished: timesteps={model.num_timesteps}")
    if resume:
        print(
            f"Resumed from: {resume_model_zip} "
            f"(initial timesteps={initial_num_timesteps})"
        )
    print(f"Checkpoint: {final_dir}")
    if tensorboard_log:
        print(f"TensorBoard log directory: {tensorboard_log}")
    if eval_on_checkpoint:
        print(f"Eval metrics: {Path(final_dir) / 'eval' / 'metrics.json'}")
    return {
        "final_checkpoint": str(final_dir),
        "num_timesteps": int(model.num_timesteps),
        "initial_num_timesteps": int(initial_num_timesteps),
        "resumed_from": str(resume_model_zip) if resume else None,
        "num_envs": num_envs,
        "observation_dim": int(raw_env.observation_space.shape[0]),
        "action_dim": int(raw_env.action_space.shape[0]),
        "frozen_action_joints": list(raw_env.frozen_joints),
        "run_name": run_paths["run_name"],
    }

def main(argv=None) -> int:
    args = parse_args(argv)
    run_training(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())