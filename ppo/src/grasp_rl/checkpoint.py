"""Helpers for resolving and validating checkpoint bundle directories."""

from __future__ import annotations

from pathlib import Path

from grasp_rl import specs


def resolve_checkpoint_source(path):
    """Return (checkpoint_dir, model_zip_path) for a bundle dir or model.zip."""
    source = Path(path).resolve()
    if not source.exists():
        raise FileNotFoundError(f"checkpoint not found: {source}")
    if source.is_dir():
        checkpoint_dir = source
        model_zip = source / "model.zip"
    else:
        checkpoint_dir = source.parent
        model_zip = source
    if not model_zip.is_file():
        raise FileNotFoundError(f"model.zip not found: {model_zip}")
    return checkpoint_dir, model_zip


def read_checkpoint_schema(checkpoint_dir) -> dict:
    schema_path = Path(checkpoint_dir) / "schema_version.txt"
    if not schema_path.is_file():
        raise FileNotFoundError(f"checkpoint schema marker not found: {schema_path}")
    values = {}
    for raw_line in schema_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip()
    return values


def validate_checkpoint_schema(
    checkpoint_dir,
    *,
    expected_observation_dim=None,
    expected_action_dim=None,
) -> dict:
    values = read_checkpoint_schema(checkpoint_dir)
    if values.get("observation_schema") != specs.OBSERVATION_SCHEMA_VERSION:
        raise ValueError(
            f"checkpoint observation schema mismatch: {values.get('observation_schema')}"
        )
    try:
        observation_dim = int(values["observation_dim"])
        action_dim = int(values["action_dim"])
    except (KeyError, ValueError) as exc:
        raise ValueError(f"invalid checkpoint dimension fields: {values}") from exc
    if observation_dim <= 0 or action_dim <= 0:
        raise ValueError(f"checkpoint dimensions must be positive: {values}")
    expected_layout_dim = specs.observation_layout(action_dim)[2]
    if observation_dim != expected_layout_dim:
        raise ValueError(
            "checkpoint observation/action dimension mismatch: "
            f"observation_dim={observation_dim}, expected={expected_layout_dim} for action_dim={action_dim}"
        )

    mismatches = {}
    if expected_observation_dim is not None and observation_dim != int(expected_observation_dim):
        mismatches["observation_dim"] = (str(observation_dim), str(int(expected_observation_dim)))
    if expected_action_dim is not None and action_dim != int(expected_action_dim):
        mismatches["action_dim"] = (str(action_dim), str(int(expected_action_dim)))
    if mismatches:
        raise ValueError(f"checkpoint schema mismatch: {mismatches}")
    return values