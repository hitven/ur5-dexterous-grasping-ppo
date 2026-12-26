import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TRAIN_PATH = ROOT / "ppo" / "train.py"
ENV_CONFIG = ROOT / "ppo" / "configs" / "env_stage1.json"
REWARD_CONFIG = ROOT / "ppo" / "configs" / "reward_stage1.json"
PPO_CONFIG = ROOT / "ppo" / "configs" / "ppo_stage1.json"

spec = importlib.util.spec_from_file_location("grasp_rl_train", TRAIN_PATH)
train_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(train_module)

try:
    import torch

    HAS_TORCH = True
except ImportError:
    torch = None
    HAS_TORCH = False


class TrainConfigTest(unittest.TestCase):
    def setUp(self):
        self.config = train_module.load_ppo_config(PPO_CONFIG)

    def test_stage1_ppo_config_matches_confirmed_network(self):
        cfg = self.config
        self.assertEqual(cfg["policy"]["name"], "MlpPolicy")
        self.assertEqual(cfg["policy"]["net_arch"], {"pi": [256, 256], "vf": [256, 256]})
        self.assertEqual(cfg["policy"]["activation"], "tanh")
        self.assertTrue(cfg["policy"]["ortho_init"])
        self.assertAlmostEqual(cfg["policy"]["log_std_init"], -0.5)
        self.assertFalse(cfg["ppo"]["use_sde"])
        self.assertAlmostEqual(cfg["ppo"]["learning_rate"], 1e-4)
        self.assertAlmostEqual(cfg["ppo"]["target_kl"], 0.03)
        self.assertEqual(cfg["training"]["num_envs"], 4)
        self.assertEqual(cfg["training"]["total_timesteps"], 200000)
        self.assertEqual(cfg["training"]["save_freq_timesteps"], 10000)
        self.assertLessEqual(
            cfg["ppo"]["batch_size"],
            cfg["ppo"]["n_steps"] * cfg["training"]["num_envs"],
        )
        self.assertTrue(cfg["training"]["eval_on_checkpoint"])
        self.assertEqual(cfg["training"]["eval_episodes"], 12)
        self.assertEqual(cfg["training"]["eval_device"], "cpu")

    def test_invalid_network_and_batch_size_are_rejected(self):
        bad_net_arch = json.loads(PPO_CONFIG.read_text(encoding="utf-8"))
        bad_net_arch["policy"]["net_arch"]["pi"] = []
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir) / "ppo_bad.json"
            temp_path.write_text(json.dumps(bad_net_arch), encoding="utf-8")
            with self.assertRaises(ValueError):
                train_module.load_ppo_config(temp_path)

        bad_batch = json.loads(PPO_CONFIG.read_text(encoding="utf-8"))
        bad_batch["ppo"]["batch_size"] = 100000
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir) / "ppo_bad_batch.json"
            temp_path.write_text(json.dumps(bad_batch), encoding="utf-8")
            with self.assertRaises(ValueError):
                train_module.load_ppo_config(temp_path)

    def test_resolve_run_paths(self):
        paths = train_module.resolve_run_paths(self.config, run_name_override="unit_test")
        self.assertEqual(paths["run_name"], "unit_test")
        self.assertEqual(paths["run_dir"], paths["model_dir"] / "unit_test")
        self.assertEqual(paths["final_dir"], paths["run_dir"] / "final")
        self.assertEqual(paths["checkpoints_dir"], paths["run_dir"] / "checkpoints")
        self.assertTrue(paths["tensorboard_log"].endswith("tensorboard"))

    def test_save_checkpoint_bundle(self):
        class DummyModel:
            num_timesteps = 1234

            @staticmethod
            def save(path):
                Path(path).write_text("fake-model", encoding="utf-8")

        with tempfile.TemporaryDirectory() as temp_dir:
            out_dir = Path(temp_dir) / "checkpoint"
            train_module.save_checkpoint(
                DummyModel(),
                out_dir,
                ENV_CONFIG,
                REWARD_CONFIG,
                PPO_CONFIG,
                {"num_envs": 4, "seed": 7},
            )
            expected_files = {
                "model.zip",
                "env_config.json",
                "reward_config.json",
                "ppo_config.json",
                "schema_version.txt",
                "run_metadata.json",
            }
            self.assertEqual({path.name for path in out_dir.iterdir()}, expected_files)
            metadata = json.loads((out_dir / "run_metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(metadata["num_timesteps"], 1234)
            self.assertEqual(metadata["observation_dim"], 138)
            self.assertEqual(metadata["action_dim"], 10)
            self.assertEqual(metadata["num_envs"], 4)
            schema_text = (out_dir / "schema_version.txt").read_text(encoding="utf-8")
            self.assertIn("observation_schema=obs_v1", schema_text)
            self.assertIn("observation_dim=138", schema_text)
            self.assertIn("action_dim=10", schema_text)

            # Relocated configs must resolve from the checkpoint directory itself.
            from grasp_rl.envs.isaac_vec_env import load_env_config

            loaded = load_env_config(out_dir / "env_config.json", out_dir / "reward_config.json")
            self.assertEqual(loaded.scene.num_envs, 1)
            self.assertTrue(loaded.action_space_path.is_file())
            self.assertTrue(loaded.palm_sensors_path.is_file())

    def test_resume_helpers(self):
        saved = json.loads(PPO_CONFIG.read_text(encoding="utf-8"))
        train_module.validate_resume_ppo_config(saved, saved)

        changed_policy = json.loads(json.dumps(saved))
        changed_policy["policy"]["net_arch"]["pi"] = [128, 128]
        with self.assertRaises(ValueError):
            train_module.validate_resume_ppo_config(changed_policy, saved)

        changed_lr = json.loads(json.dumps(saved))
        changed_lr["ppo"]["learning_rate"] = 1e-4
        train_module.validate_resume_ppo_config(changed_lr, saved)

        changed_ppo = json.loads(json.dumps(saved))
        changed_ppo["ppo"]["n_steps"] = 256
        with self.assertRaises(ValueError):
            train_module.validate_resume_ppo_config(changed_ppo, saved)

        changed_kl = json.loads(json.dumps(saved))
        changed_kl["ppo"]["target_kl"] = 0.08
        train_module.validate_resume_ppo_config(changed_kl, saved)

        self.assertEqual(train_module.resolve_resume_target(1024, 2048), 2048)
        with self.assertRaises(ValueError):
            train_module.resolve_resume_target(2048, 2048)

        self.assertEqual(
            train_module.infer_run_name(Path("artifacts/models/demo/checkpoints/step_000000001")),
            "demo",
        )
        self.assertEqual(
            train_module.infer_run_name(Path("artifacts/models/demo/final")),
            "demo",
        )

    def test_resume_learning_rate_override_updates_schedule_and_optimizer(self):
        class DummyOptimizer:
            def __init__(self):
                self.param_groups = [{"lr": 3e-4}]

        class DummyModel:
            def __init__(self):
                self.learning_rate = 3e-4
                self.policy = type(
                    "DummyPolicy", (), {"optimizer": DummyOptimizer()}
                )()
                self.schedule_updates = 0

            def _setup_lr_schedule(self):
                self.schedule_updates += 1

        model = DummyModel()
        train_module.apply_resume_learning_rate(model, 1e-4)
        self.assertAlmostEqual(model.learning_rate, 1e-4)
        self.assertAlmostEqual(model.policy.optimizer.param_groups[0]["lr"], 1e-4)
        self.assertEqual(model.schedule_updates, 1)

        with self.assertRaises(ValueError):
            train_module.apply_resume_learning_rate(model, 0.0)

    @unittest.skipUnless(HAS_TORCH, "PyTorch is not available in this Python environment")
    def test_build_policy_kwargs(self):
        kwargs = train_module.build_policy_kwargs(self.config["policy"])
        self.assertEqual(kwargs["net_arch"], {"pi": [256, 256], "vf": [256, 256]})
        self.assertIs(kwargs["activation_fn"], torch.nn.Tanh)
        self.assertTrue(kwargs["ortho_init"])
        self.assertAlmostEqual(kwargs["log_std_init"], -0.5)


if __name__ == "__main__":
    unittest.main()