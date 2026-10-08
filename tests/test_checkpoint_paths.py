"""Check migrated checkpoint pointers using small, trusted project checkpoints."""

import random
import tempfile
import unittest
from pathlib import Path

import torch

from train import load_resume_checkpoint


class CheckpointPathTests(unittest.TestCase):
    def test_source_server_pointer_falls_back_to_local_basename(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            target = root / "checkpoint_step_00000001.pt"
            torch.save({"model_trainable": {}, "step": 1, "rng_state": {"python": random.getstate()}}, target)
            pointer = root / "latest.pt"
            torch.save({"path": "/missing/source/server/run/" + target.name}, pointer)
            checkpoint, resolved = load_resume_checkpoint(pointer)
            self.assertEqual(resolved, target)
            self.assertEqual(checkpoint["step"], 1)

    def test_relative_checkpoint_pointer_still_works(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            target = root / "checkpoint.pt"
            torch.save({"model_trainable": {}, "step": 2}, target)
            pointer = root / "latest.pt"
            torch.save({"path": target.name}, pointer)
            checkpoint, resolved = load_resume_checkpoint(pointer)
            self.assertEqual(resolved, target)
            self.assertEqual(checkpoint["step"], 2)

    def test_missing_pointer_target_is_reported(self):
        with tempfile.TemporaryDirectory() as directory:
            pointer = Path(directory) / "latest.pt"
            torch.save({"path": "/missing/source/server/run/not_found.pt"}, pointer)
            with self.assertRaisesRegex(FileNotFoundError, "Pointer checkpoint"):
                load_resume_checkpoint(pointer)


if __name__ == "__main__":
    unittest.main()
