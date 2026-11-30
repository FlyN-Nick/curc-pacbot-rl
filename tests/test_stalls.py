"""
Stalls: evaluate_games flags games that go STALL_FLAG moves without their score, lives or board
changing and, with stall_end, ends them; Targets.cut completes a game cut short; training cuts
stalled self-play games short (--stall_moves); and cpu_tail moves the last games' search to the CPU.

Run from src/: python -m unittest discover ../tests
"""

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

import alphazero
import utils
from alphazero import NetworkEvaluator, Targets, evaluate_games
from pacbot_rs import GumbelConfig

SRC = Path(__file__).resolve().parent.parent / "src"
OBS = utils.replay_buffer_obs_config()
CPU = torch.device("cpu")


class Stay(torch.nn.Module):
    """Always stays put (and values every state at 0): nothing happens until a ghost arrives."""

    def forward(self, obs):
        logits = torch.zeros(obs.shape[0], utils.NUM_ACTIONS)
        logits[:, 0] = 10.0
        return logits, torch.zeros(obs.shape[0])


def play(**kw):
    return evaluate_games(Stay(), CPU, utils.ENV_VERSION, OBS, [8, 12], range(1, 4), max_steps=3000, **kw)


class StallTests(unittest.TestCase):
    def setUp(self):
        self._full = utils.full_game()
        utils.set_full_game(False)

    def tearDown(self):
        utils.set_full_game(self._full)

    def test_off_by_default_games_play_to_their_end(self):
        for r in play():
            self.assertFalse(r["stall_ended"])
            self.assertEqual(r["lives"], 2)  # staying put, Pacman is caught: the game ends there
            self.assertEqual(r["longest_quiet"], r["steps"] - 1)  # nothing changed until then

    def test_a_stall_ends_the_game_with_stall_end(self):
        for r, whole in zip(play(stall_end=50), play()):
            self.assertTrue(r["stall_ended"])
            self.assertEqual((r["steps"], r["longest_quiet"], r["lives"], r["score"]), (50, 50, 3, 0))
            self.assertGreater(whole["steps"], 50)  # would have played on

    def test_flags_stalls_and_where_they_start(self):
        saved = alphazero.STALL_FLAG
        try:
            alphazero.STALL_FLAG = 40
            flagged = play()
        finally:
            alphazero.STALL_FLAG = saved
        for r, plain in zip(flagged, play()):
            self.assertTrue(r["stalled"])
            self.assertEqual(r["stall_start"], 0)  # quiet from the first move
            self.assertFalse(plain["stalled"])  # 1,000 quiet moves never happen here
            self.assertIsNone(plain["stall_start"])
            # Flagging changes nothing about the game
            self.assertEqual({k: r[k] for k in ("score", "steps", "lives")}, {k: plain[k] for k in ("score", "steps", "lives")})

    def test_the_move_log_records_stall_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = os.path.join(tmp, "moves")
            first = play(stall_end=50, move_log=log)
            self.assertIn('"stall_end": 50', open(log).readline())
            self.assertEqual(play(stall_end=50, move_log=log), first)  # resumes it
            play(move_log=log)  # another evaluation: the old log is moved aside
            self.assertTrue(os.path.exists(log + ".stale"))
            self.assertNotIn("stall_end", open(log).readline())  # (logs without it look as before)


class TargetsCutTests(unittest.TestCase):
    def test_a_cut_game_bootstraps_from_its_last_state(self):
        targets = Targets(num_games=1, td_steps=3, discount=0.5)
        legal, policy = np.ones(5, bool), np.full(5, 0.2, np.float32)
        out = []
        for k, (value, reward) in enumerate([(1.0, 0.1), (2.0, 0.2), (4.0, 0.3)]):
            out += targets.add(0, np.full(1, k, np.float32), legal, policy, value, reward)
        self.assertEqual(out, [])  # 3 moves: none has its value target yet
        cut = targets.cut(0)
        # The last move (value 4) is dropped; the others bootstrap from its search value
        self.assertEqual([float(e.obs[0]) for e in cut], [0.0, 1.0])
        np.testing.assert_allclose([e.value for e in cut], [0.1 + 0.5 * (0.2 + 0.5 * 4.0), 0.2 + 0.5 * 4.0])
        self.assertEqual(targets.cut(0), [])  # nothing left
        self.assertEqual(targets.end(0), [])


class CpuTailTests(unittest.TestCase):
    def test_on_the_cpu_already_nothing_changes(self):
        net = Stay()
        evaluator = NetworkEvaluator(net, CPU)
        self.assertIs(alphazero._on_cpu(evaluator), evaluator)
        f = lambda obs, legal: None  # an evaluator without a device: left alone
        self.assertIs(alphazero._on_cpu(f), f)
        search = GumbelConfig(num_simulations=4, gumbel_scale=0.0)
        kw = dict(search=search, max_steps=60)
        a = evaluate_games(net, CPU, utils.ENV_VERSION, OBS, [8], range(1, 4), **kw)
        b = evaluate_games(net, CPU, utils.ENV_VERSION, OBS, [8], range(1, 4), cpu_tail=10, **kw)
        self.assertEqual(a, b)

    @unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
    def test_a_cuda_evaluator_moves_to_the_cpu_with_the_same_outputs(self):
        from pacbot_rs import PacmanGym
        import models
        net = models.PVNetV2(utils.OBS_SHAPE, utils.NUM_ACTIONS).cuda().eval()
        cuda = NetworkEvaluator(net, torch.device("cuda"))
        cpu = alphazero._on_cpu(cuda)
        self.assertEqual(cpu.device.type, "cpu")
        env = PacmanGym(utils.speed_configuration(8))
        obs = np.stack([env.obs_numpy(OBS)] * 3)
        legal = np.ones((3, 5), bool)
        for x, y in zip(cuda(obs, legal), cpu(obs, legal)):
            np.testing.assert_allclose(x, y, rtol=1e-3, atol=1e-3)


class TrainingStallTests(unittest.TestCase):
    def test_trains_cutting_stalled_games_short(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = subprocess.run(
                [sys.executable, "-m", "algorithms.train_alphazero", "--no-wandb", "--device", "cpu",
                 "--checkpoint-dir", tmp, "--num_games", "4", "--num_moves", "160", "--num_simulations", "2",
                 "--min_buffer", "16", "--batch_size", "8", "--max_speed", "8", "--stall_moves", "3",
                 "--eval_every", "1000000", "--search_eval_every", "1000000", "--checkpoint_every", "160"],
                cwd=SRC, capture_output=True, text=True, timeout=600)
            self.assertEqual(out.returncode, 0, out.stderr[-2000:])
            ck = torch.load(Path(tmp) / "model-latest.ckpt.pt", map_location="cpu", weights_only=False)
            self.assertEqual(ck["config"]["stall_moves"], 3)


if __name__ == "__main__":
    unittest.main()
