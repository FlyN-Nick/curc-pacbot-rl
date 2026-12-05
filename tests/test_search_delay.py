"""
evaluate_games(search_delay=...) and PACBOT_SEARCH_LATENCY_MAX / PACBOT_SEARCH_STALL (utils.search_delay):
the delays the search assumes, apart from the games' own. Unset, the search assumes the games'
delays, exactly as before.

Run from src/: python -m unittest discover ../tests
"""

import json
import os
import sys
import tempfile
import unittest

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
from test_alphazero import OBS_CONFIG, random_states  # noqa: E402

import alphazero  # noqa: E402
import utils  # noqa: E402
from pacbot_rs import GumbelConfig, gumbel_search  # noqa: E402

DELAY_VARS = ("PACBOT_LATENCY_MAX", "PACBOT_STALL_PROB", "PACBOT_STALL_MIN", "PACBOT_STALL_MAX",
              "PACBOT_SEARCH_LATENCY_MAX", "PACBOT_SEARCH_STALL")


def pseudo_network(obs, legal):
    """A fixed function of the observation: values and policies that differ between states."""
    flat = obs.reshape(len(obs), -1)
    w = np.random.default_rng(0).normal(size=(flat.shape[1], 6)).astype(np.float32) * 0.01
    out = flat @ w
    return np.tanh(out[:, 0]).astype(np.float32), (3 * out[:, 1:]).astype(np.float32)


def header(log):
    with open(log) as f:
        return json.loads(f.readline())


class SearchDelayTests(unittest.TestCase):
    def setUp(self):
        self._saved = {k: os.environ.pop(k, None) for k in DELAY_VARS}

    def tearDown(self):
        for k, v in self._saved.items():
            os.environ.pop(k, None)
            if v is not None:
                os.environ[k] = v

    def play(self, latency=0, stall=None, max_steps=60, **kw):
        os.environ["PACBOT_LATENCY_MAX"] = str(latency)
        if stall is not None:
            utils.set_stall_delay(*stall)
        return alphazero.evaluate_games(torch.nn.Module(), torch.device("cpu"), utils.ENV_VERSION, OBS_CONFIG,
                                        [4, 8], range(1, 4), search=GumbelConfig(num_simulations=16, gumbel_scale=0.0),
                                        evaluator=pseudo_network, max_steps=max_steps, **kw)

    def test_unset_by_default(self):
        self.assertIsNone(utils.search_delay())
        os.environ["PACBOT_SEARCH_LATENCY_MAX"] = "0"
        self.assertEqual(utils.search_delay(), (0, 0.0, 0, 0))
        os.environ["PACBOT_SEARCH_LATENCY_MAX"] = "6"
        os.environ["PACBOT_SEARCH_STALL"] = "0.01,24,120"
        self.assertEqual(utils.search_delay(), (6, 0.01, 24, 120))
        del os.environ["PACBOT_SEARCH_LATENCY_MAX"]
        self.assertEqual(utils.search_delay(), (0, 0.01, 24, 120))
        for bad in ("0.01,24", "2,0,1", "0.1,30,20"):
            os.environ["PACBOT_SEARCH_STALL"] = bad
            with self.assertRaises(ValueError):
                utils.search_delay()
        with self.assertRaises(ValueError):
            utils.check_delay((-1, 0.0, 0, 0))

    def test_assuming_the_games_own_delays_changes_nothing(self):
        # The same games, the search told the delays it would assume anyway: exactly as before
        for latency, stall in ((0, None), (6, None), (6, (0.05, 24, 48))):
            plain = self.play(latency, stall)
            given = self.play(latency, stall, search_delay=(latency, *(stall or (0.0, 0, 0))))
            self.assertEqual(plain, given)

    def test_the_search_assumes_the_given_delay_and_the_game_keeps_its_own(self):
        envs = random_states(6, seed=41)
        for e in envs:
            e.latency_max = 8
        seeds = [e.latency_seed for e in envs]
        config = GumbelConfig(num_simulations=24, gumbel_scale=0.0)
        with alphazero._assumed_delay(envs, (0, 0.0, 0, 0)):
            assumed = gumbel_search(envs, pseudo_network, config, OBS_CONFIG, 3)
        # As a search of the same games without latency
        plain = [e.copy(reseed=False) for e in envs]
        for e in plain:
            e.latency_max = 0
        for x, y in zip(assumed, gumbel_search(plain, pseudo_network, config, OBS_CONFIG, 3)):
            self.assertTrue(np.array_equal(x, y))
        # And the games still have their delays, and their coming ones
        self.assertEqual([e.latency_max for e in envs], [8] * 6)
        self.assertEqual([e.latency_seed for e in envs], seeds)
        self.assertEqual([(e.stall_prob, e.stall_min, e.stall_max) for e in envs], [(0.0, 0, 0)] * 6)
        # Restored even if the search fails
        with self.assertRaises(RuntimeError):
            with alphazero._assumed_delay(envs, (3, 0.5, 1, 2)):
                raise RuntimeError
        self.assertEqual([(e.latency_max, e.stall_prob, e.stall_min, e.stall_max) for e in envs], [(8, 0.0, 0, 0)] * 6)

    def test_a_search_assuming_no_delay_plays_differently_under_delay(self):
        # (A check the option reaches the search: over these games some moves differ)
        self.assertNotEqual(self.play(8, max_steps=200), self.play(8, max_steps=200, search_delay=(0, 0.0, 0, 0)))

    def test_move_log_names_it_only_when_given(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = os.path.join(tmp, "moves")
            self.play(4, move_log=log, max_steps=10)
            self.assertNotIn("search_delay", header(log))
            first = self.play(4, move_log=log, max_steps=30, search_delay=(0, 0.0, 0, 0))
            self.assertEqual(header(log)["search_delay"], [0, 0.0, 0, 0])
            # Resumes from its own log with the same results
            self.assertEqual(self.play(4, move_log=log, max_steps=30, search_delay=(0, 0.0, 0, 0)), first)


if __name__ == "__main__":
    unittest.main()
