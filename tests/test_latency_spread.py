"""
train_alphazero --latency_spread: each delayed self-play game draws its own latency_max from
0..=latency_max at every new game, so the network trains on a spread of delays. Off (the
default), every delayed game has latency_max and nothing is drawn, so training is as before.

Run from src/: python -m unittest discover -s ../tests -p test_latency_spread.py
"""

import random
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import torch

from algorithms.train_alphazero import game_latency

SRC = Path(__file__).resolve().parent.parent / "src"


class GameLatencyTests(unittest.TestCase):
    def test_off_is_the_runs_latency_and_draws_nothing(self):
        rng = random.Random(3)
        state = rng.getstate()
        self.assertEqual([game_latency(8, False, rng) for _ in range(20)], [8] * 20)
        self.assertEqual(rng.getstate(), state)  # the rest of training draws exactly as before

    def test_spread_draws_every_latency_up_to_the_runs(self):
        rng = random.Random(3)
        counts = Counter(game_latency(8, True, rng) for _ in range(4500))
        self.assertEqual(set(counts), set(range(9)))
        self.assertTrue(all(400 <= n <= 600 for n in counts.values()), counts)  # about 500 each
        self.assertEqual(game_latency(0, True, rng), 0)


class TrainingTests(unittest.TestCase):
    def test_trains_with_a_spread_and_records_it(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = subprocess.run(
                [sys.executable, "-m", "algorithms.train_alphazero", "--no-wandb", "--device", "cpu",
                 "--checkpoint-dir", tmp, "--num_games", "4", "--num_moves", "160", "--num_simulations", "2",
                 "--min_buffer", "16", "--batch_size", "8", "--max_speed", "8", "--latency_max", "4",
                 "--latency_spread", "true", "--clean_game_proportion", "0.5",
                 "--eval_every", "1000000", "--search_eval_every", "1000000", "--checkpoint_every", "160"],
                cwd=SRC, capture_output=True, text=True, timeout=600)
            self.assertEqual(out.returncode, 0, out.stderr[-2000:])
            ck = torch.load(Path(tmp) / "model-latest.ckpt.pt", map_location="cpu", weights_only=False)
            self.assertTrue(ck["config"]["latency_spread"])
            self.assertEqual(ck["config"]["latency_max"], 4)


if __name__ == "__main__":
    unittest.main()
