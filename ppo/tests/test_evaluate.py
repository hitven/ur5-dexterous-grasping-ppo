import importlib.util
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EVALUATE_PATH = ROOT / "ppo" / "evaluate.py"
spec = importlib.util.spec_from_file_location("grasp_rl_evaluate", EVALUATE_PATH)
evaluate_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evaluate_module)


class EvaluateHelpersTest(unittest.TestCase):
    @staticmethod
    def episode(
        success,
        failed,
        timeout,
        reward,
        min_distance,
        min_angle,
        max_hold_steps,
        collision=False,
    ):
        return {
            "success": success,
            "failed": failed,
            "timeout": timeout,
            "total_reward": reward,
            "episode_length": 100,
            "min_pregrasp_distance": min_distance,
            "min_pregrasp_angle_deg": min_angle,
            "max_pregrasp_hold_steps": max_hold_steps,
            "max_cube_lift": 0.0,
            "grasp_valid_steps": 0,
            "max_grasp_hold_steps": 0,
            "severe_collision": collision,
            "severe_collision_steps": 2 if collision else 0,
        }

    def test_summarize_episodes(self):
        episodes = [
            self.episode(True, False, False, 25.0, 0.11, 15.0, 15),
            self.episode(
                False, True, False, 1.0, 0.24, 45.0, 0, collision=True
            ),
        ]
        summary = evaluate_module.summarize_episodes(episodes)
        self.assertEqual(summary["num_episodes"], 2)
        self.assertAlmostEqual(summary["success_rate"], 0.5)
        self.assertAlmostEqual(summary["failed_rate"], 0.5)
        self.assertAlmostEqual(summary["timeout_rate"], 0.0)
        self.assertAlmostEqual(summary["severe_collision_rate"], 0.5)
        self.assertAlmostEqual(summary["mean_total_reward"], 13.0)
        self.assertAlmostEqual(summary["mean_min_pregrasp_distance"], 0.175)
        self.assertAlmostEqual(summary["mean_min_pregrasp_angle_deg"], 30.0)
        self.assertAlmostEqual(summary["mean_max_pregrasp_hold_steps"], 7.5)
        self.assertAlmostEqual(summary["mean_max_cube_lift"], 0.0)
        self.assertAlmostEqual(summary["mean_grasp_valid_steps"], 0.0)
        self.assertAlmostEqual(summary["mean_max_grasp_hold_steps"], 0.0)
        self.assertAlmostEqual(summary["mean_severe_collision_steps"], 1.0)

    def test_resolve_eval_configs(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            checkpoint_dir = Path(temp_dir)
            env_path = checkpoint_dir / "env_config.json"
            reward_path = checkpoint_dir / "reward_config.json"
            env_path.write_text("{}", encoding="utf-8")
            reward_path.write_text("{}", encoding="utf-8")
            resolved_env, resolved_reward = evaluate_module.resolve_eval_configs(checkpoint_dir)
            self.assertEqual(resolved_env, env_path.resolve())
            self.assertEqual(resolved_reward, reward_path.resolve())
            with self.assertRaises(FileNotFoundError):
                evaluate_module.resolve_eval_configs(
                    checkpoint_dir, env_config_path=checkpoint_dir / "missing.json"
                )

    def test_empty_episode_list_is_rejected(self):
        with self.assertRaises(ValueError):
            evaluate_module.summarize_episodes([])


if __name__ == "__main__":
    unittest.main()