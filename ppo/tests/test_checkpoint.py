import tempfile
import unittest
from pathlib import Path

from grasp_rl.checkpoint import (
    resolve_checkpoint_source,
    validate_checkpoint_schema,
)


def write_schema(checkpoint_dir: Path, observation_dim: int = 138, action_dim: int = 10):
    (checkpoint_dir / "schema_version.txt").write_text(
        "observation_schema=obs_v1\n"
        f"observation_dim={observation_dim}\n"
        f"action_dim={action_dim}\n",
        encoding="utf-8",
    )


class CheckpointHelpersTest(unittest.TestCase):
    def test_resolve_checkpoint_directory_and_model_zip(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            checkpoint_dir = Path(temp_dir) / "ckpt"
            checkpoint_dir.mkdir()
            model_zip = checkpoint_dir / "model.zip"
            model_zip.write_text("fake", encoding="utf-8")
            resolved_dir, resolved_zip = resolve_checkpoint_source(checkpoint_dir)
            self.assertEqual(resolved_dir, checkpoint_dir.resolve())
            self.assertEqual(resolved_zip, model_zip.resolve())
            resolved_dir2, resolved_zip2 = resolve_checkpoint_source(model_zip)
            self.assertEqual(resolved_dir2, checkpoint_dir.resolve())
            self.assertEqual(resolved_zip2, model_zip.resolve())

    def test_validate_checkpoint_schema_supports_action_modes(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            checkpoint_dir = Path(temp_dir)
            write_schema(checkpoint_dir, observation_dim=138, action_dim=10)
            schema = validate_checkpoint_schema(checkpoint_dir)
            self.assertEqual(schema["observation_schema"], "obs_v1")
            self.assertEqual(schema["observation_dim"], "138")
            self.assertEqual(schema["action_dim"], "10")

            write_schema(checkpoint_dir, observation_dim=147, action_dim=13)
            schema = validate_checkpoint_schema(checkpoint_dir)
            self.assertEqual(schema["observation_dim"], "147")
            self.assertEqual(
                validate_checkpoint_schema(
                    checkpoint_dir,
                    expected_observation_dim=147,
                    expected_action_dim=13,
                )["action_dim"],
                "13",
            )
            with self.assertRaises(ValueError):
                validate_checkpoint_schema(
                    checkpoint_dir,
                    expected_observation_dim=138,
                    expected_action_dim=10,
                )

    def test_invalid_missing_zero_or_inconsistent_dimensions_are_rejected(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            checkpoint_dir = Path(temp_dir)
            write_schema(checkpoint_dir, observation_dim=0, action_dim=10)
            with self.assertRaises(ValueError):
                validate_checkpoint_schema(checkpoint_dir)
            write_schema(checkpoint_dir, observation_dim=146, action_dim=10)
            with self.assertRaises(ValueError):
                validate_checkpoint_schema(checkpoint_dir)

    def test_missing_model_or_schema_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            checkpoint_dir = Path(temp_dir)
            with self.assertRaises(FileNotFoundError):
                resolve_checkpoint_source(checkpoint_dir)
            (checkpoint_dir / "model.zip").write_text("fake", encoding="utf-8")
            with self.assertRaises(FileNotFoundError):
                validate_checkpoint_schema(checkpoint_dir)


if __name__ == "__main__":
    unittest.main()