"""Map normalized policy actions to full articulated joint targets."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping

import numpy as np

from grasp_rl.specs import FULL_ACTION_DIM, FULL_ACTION_JOINTS, resolve_action_joints


class ActionMapper:
    """Convert active normalized increments into full articulated joint targets."""

    def __init__(
        self,
        action_config: dict,
        coupling_config: dict,
        dof_names,
        dof_lower,
        dof_upper,
        frozen_joints=(),
    ):
        self.dof_names = tuple(str(name) for name in dof_names)
        if len(set(self.dof_names)) != len(self.dof_names):
            raise ValueError("dof_names must be unique")

        self.dof_lower = np.asarray(dof_lower, dtype=np.float64)
        self.dof_upper = np.asarray(dof_upper, dtype=np.float64)
        if self.dof_lower.shape != (len(self.dof_names),) or self.dof_upper.shape != (len(self.dof_names),):
            raise ValueError("joint limit arrays must match dof_names length")
        if np.any(self.dof_upper <= self.dof_lower):
            raise ValueError("upper joint limits must exceed lower limits")

        self.dof_index = {name: index for index, name in enumerate(self.dof_names)}
        actions = action_config.get("actions", [])
        if len(actions) != FULL_ACTION_DIM:
            raise ValueError(f"expected {FULL_ACTION_DIM} action definitions, got {len(actions)}")
        if [item.get("index") for item in actions] != list(range(FULL_ACTION_DIM)):
            raise ValueError("full action catalog indices must be contiguous from 0 to 12")
        config_joints = tuple(item.get("joint") for item in actions)
        if config_joints != FULL_ACTION_JOINTS:
            raise ValueError(f"full action order mismatch: {config_joints}")

        self.frozen_joints = tuple(str(name) for name in frozen_joints)
        missing_frozen = [name for name in self.frozen_joints if name not in self.dof_index]
        if missing_frozen:
            raise ValueError(f"frozen joints missing from dof_names: {missing_frozen}")
        self.action_joints = resolve_action_joints(self.frozen_joints)
        self.action_dim = len(self.action_joints)
        if self.action_dim <= 0:
            raise ValueError("at least one action joint must remain active")

        action_by_joint = {item["joint"]: item for item in actions}
        active_actions = [action_by_joint[name] for name in self.action_joints]
        missing_action_joints = [name for name in self.action_joints if name not in self.dof_index]
        if missing_action_joints:
            raise ValueError(f"action joints missing from dof_names: {missing_action_joints}")

        control = action_config.get("control", {})
        self.action_min = float(control.get("action_min", -1.0))
        self.action_max = float(control.get("action_max", 1.0))
        if self.action_max <= self.action_min:
            raise ValueError("action_max must exceed action_min")

        self.action_dof_indices = np.asarray(
            [self.dof_index[name] for name in self.action_joints], dtype=np.int64
        )
        self.frozen_dof_indices = np.asarray(
            [self.dof_index[name] for name in self.frozen_joints], dtype=np.int64
        )
        self.frozen_target = 0.0
        self.action_lower = np.asarray(
            [float(item["lower"]) for item in active_actions], dtype=np.float64
        )
        self.action_upper = np.asarray(
            [float(item["upper"]) for item in active_actions], dtype=np.float64
        )
        self.delta_q_max = np.asarray(
            [float(item["delta_q_max"]) for item in active_actions], dtype=np.float64
        )
        if np.any(self.delta_q_max <= 0.0):
            raise ValueError("delta_q_max must be positive")

        couplings = coupling_config.get("couplings", [])
        action_set = set(self.action_joints)
        self.coupling_pairs = tuple((item["joint"], item["master"]) for item in couplings)
        self._coupling_ops = []
        for item in couplings:
            child, master = item["joint"], item["master"]
            if child not in self.dof_index:
                raise ValueError(f"coupling child missing from dof_names: {child}")
            if master not in self.dof_index:
                raise ValueError(f"coupling master missing from dof_names: {master}")
            if child in action_set:
                raise ValueError(f"coupling child cannot be an action joint: {child}")
            if master not in action_set:
                raise ValueError(f"coupling master must be an active action joint: {master}")
            self._coupling_ops.append(
                (
                    self.dof_index[child],
                    self.dof_index[master],
                    float(item.get("multiplier", 1.0)),
                    float(item.get("offset", 0.0)),
                )
            )

        coupling_children = {child for child, _ in self.coupling_pairs}
        non_action = set(self.dof_names) - action_set
        expected_non_action = coupling_children | set(self.frozen_joints)
        if non_action != expected_non_action:
            raise ValueError("all non-action DOFs must be explicitly coupled or frozen")
        self.passive_joints = tuple(
            name for name in self.dof_names if name in coupling_children
        )
        self.num_dofs = len(self.dof_names)

    @classmethod
    def from_json(
        cls,
        action_space_path,
        coupling_path,
        dof_names,
        dof_lower,
        dof_upper,
        frozen_joints=(),
    ):
        action_path = Path(action_space_path)
        coupling_path = Path(coupling_path)
        action_config = json.loads(action_path.read_text(encoding="utf-8"))
        coupling_config = json.loads(coupling_path.read_text(encoding="utf-8"))
        return cls(
            action_config,
            coupling_config,
            dof_names,
            dof_lower,
            dof_upper,
            frozen_joints=frozen_joints,
        )

    def initialize_targets(self, initial_q: Mapping[str, float] | None = None) -> np.ndarray:
        """Create q_target_0 = q_init, with frozen joints fixed at zero."""
        targets = np.zeros(self.num_dofs, dtype=np.float64)
        if initial_q is not None:
            for name, value in initial_q.items():
                if name not in self.dof_index:
                    raise ValueError(f"unknown initial joint: {name}")
                targets[self.dof_index[name]] = float(value)
        targets = np.clip(targets, self.dof_lower, self.dof_upper)
        self._apply_frozen(targets)
        self._apply_coupling(targets)
        targets = np.clip(targets, self.dof_lower, self.dof_upper)
        self._apply_frozen(targets)
        return targets.astype(np.float32)

    def update(self, current_targets, normalized_actions) -> np.ndarray:
        """Apply one policy step to a single target vector or a batch of them."""
        targets = np.asarray(current_targets, dtype=np.float64)
        actions = np.asarray(normalized_actions, dtype=np.float64)
        if actions.ndim == 0 or actions.shape[-1] != self.action_dim:
            raise ValueError(
                f"last action dimension must be {self.action_dim}, got {actions.shape}"
            )
        if targets.ndim == 0 or targets.shape[-1] != self.num_dofs:
            raise ValueError(
                f"last target dimension must be {self.num_dofs}, got {targets.shape}"
            )
        if actions.shape[:-1] != targets.shape[:-1]:
            raise ValueError(f"batch shapes do not match: {actions.shape} vs {targets.shape}")

        clipped_actions = np.clip(actions, self.action_min, self.action_max)
        next_targets = targets.copy()
        for action_index, dof_index in enumerate(self.action_dof_indices):
            next_targets[..., dof_index] += (
                clipped_actions[..., action_index] * self.delta_q_max[action_index]
            )

        next_targets = np.clip(next_targets, self.dof_lower, self.dof_upper)
        self._apply_frozen(next_targets)
        self._apply_coupling(next_targets)
        next_targets = np.clip(next_targets, self.dof_lower, self.dof_upper)
        self._apply_frozen(next_targets)
        return next_targets.astype(np.float32)

    def _apply_frozen(self, targets: np.ndarray) -> None:
        for dof_index in self.frozen_dof_indices:
            targets[..., dof_index] = self.frozen_target

    def _apply_coupling(self, targets: np.ndarray) -> None:
        for child_idx, master_idx, multiplier, offset in self._coupling_ops:
            targets[..., child_idx] = multiplier * targets[..., master_idx] + offset