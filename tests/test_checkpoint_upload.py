"""
utils.upload_checkpoint: training runs save their checkpoints to W&B, without W&B keeping a
second copy of each on this machine.

Run from src/: python -m unittest discover ../tests
"""

import os
import re
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import utils

SRC = Path(utils.__file__).resolve().parent


class FakeRun:
    disabled = False

    def __init__(self) -> None:
        self.logged = []

    def log_artifact(self, artifact) -> None:
        self.logged.append(artifact)


class UploadCheckpointTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.path = self.tmp / "exp0" / "model-moves000501760.ckpt.pt"
        self.path.parent.mkdir()
        self.path.write_bytes(b"weights" * 1000)

    def test_uploads_the_file_without_caching_a_copy(self):
        run = FakeRun()
        dirs = {v: str(self.tmp / v) for v in ("WANDB_CACHE_DIR", "WANDB_DATA_DIR")}
        with mock.patch.dict(os.environ, dirs):
            utils.upload_checkpoint(run, self.path)
        (artifact,) = run.logged
        self.assertEqual((artifact.name, artifact.type), ("exp0-model-moves000501760", "model"))
        self.assertEqual(list(artifact.manifest.entries), [self.path.name])
        copies = [p for p in self.tmp.rglob("*") if p.is_file() and p != self.path and p.stat().st_size == self.path.stat().st_size]
        self.assertEqual(copies, [])

    def test_off_without_wandb_and_never_stops_training(self):
        utils.upload_checkpoint(None, self.path)
        disabled = FakeRun()
        disabled.disabled = True
        utils.upload_checkpoint(disabled, self.path)
        self.assertEqual(disabled.logged, [])
        with mock.patch("builtins.print") as printed:
            utils.upload_checkpoint(FakeRun(), self.path.with_name("missing.ckpt.pt"))
        printed.assert_called_once()

    def test_every_training_script_uploads(self):
        for script in ("train_dqn", "train_alphazero", "train_ppo"):
            with self.subTest(script=script):
                self.assertRegex((SRC / "algorithms" / f"{script}.py").read_text(), re.compile(r"upload_checkpoint\((wandb\.)?run, "))


if __name__ == "__main__":
    unittest.main()
