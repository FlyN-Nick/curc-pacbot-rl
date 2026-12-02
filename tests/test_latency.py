"""
Latency (PacmanGym.latency_max, utils.set_latency_max): before each move the game runs a random
0 to latency_max extra ticks with Pacman still on his square while the ghosts move, as when the
robot carries a move out late. Off (0, the default), games are exactly as without it.

Run from src/: python -m unittest discover ../tests
"""

import os
import random
import unittest

import numpy as np

import utils
from pacbot_rs import GumbelConfig, PacmanGym, PacmanGymConfiguration, gumbel_search
from utils import ENV_VERSION

OBS = PacmanGymConfiguration({})
SPEED = 8


def ticks(env: PacmanGym) -> int:
    """The game's tick counter (the first two bytes of the server's game state message)."""
    b = env.game_state_bytes()
    return b[0] << 8 | b[1]


def game(seed: int, latency: int = 0) -> PacmanGym:
    env = PacmanGym(utils.speed_configuration(SPEED), seed=seed)
    env.env_version = ENV_VERSION
    env.latency_max = latency
    return env


def play(env: PacmanGym, moves: int, move_seed: int) -> list:
    """Random legal moves; each step's (reward, done, ticks so far, state bytes)."""
    rng = random.Random(move_seed)
    out = []
    for _ in range(moves):
        legal = [a for a, ok in enumerate(env.action_mask()) if ok]
        reward, done = env.step(rng.choice(legal))
        out.append((reward, done, ticks(env), bytes(env.game_state_bytes())))
        if done:
            break
    return out


class LatencyTests(unittest.TestCase):
    def setUp(self):
        self._saved = {k: os.environ.get(k) for k in ("PACBOT_LATENCY_MAX", "PACBOT_STALL_PROB", "PACBOT_STALL_MIN", "PACBOT_STALL_MAX")}

    def tearDown(self):
        for k, v in self._saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def test_off_by_default(self):
        for k in self._saved:
            os.environ.pop(k, None)
        self.assertEqual(utils.latency_max(), 0)
        self.assertEqual(utils.stall_delay(), (0.0, 0, 0))
        env = PacmanGym(OBS)
        self.assertEqual(env.latency_max, 0)
        self.assertEqual((env.stall_prob, env.stall_min, env.stall_max), (0.0, 0, 0))
        gym = utils.make_gym(OBS, ENV_VERSION, seed=1)
        self.assertEqual(gym.latency_max, 0)
        self.assertEqual((gym.stall_prob, gym.stall_min, gym.stall_max), (0.0, 0, 0))
        utils.set_latency_max(3)
        utils.set_stall_delay(0.1, 24, 120)
        gym2 = utils.make_gym(OBS, ENV_VERSION, seed=1)
        self.assertEqual(gym2.latency_max, 3)
        self.assertEqual((gym2.stall_prob, gym2.stall_min, gym2.stall_max), (0.1, 24, 120))
        with self.assertRaises(ValueError):
            utils.set_latency_max(-1)
        with self.assertRaises(ValueError):
            utils.set_stall_delay(1.5, 0, 10)
        with self.assertRaises(ValueError):
            utils.set_stall_delay(0.1, 30, 10)

    def test_off_the_latency_seed_changes_nothing(self):
        # With no latency nothing is drawn, so its seed can't affect the game
        a, b = game(5), game(5)
        b.latency_seed = 12345
        self.assertEqual(play(a, 300, 1), play(b, 300, 1))
        for steps in (play(game(5), 300, 1),):
            gaps = np.diff([0] + [s[2] for s in steps if not s[1]])
            self.assertTrue((gaps == SPEED).all())  # every move takes exactly the speed's ticks

    def test_each_move_comes_0_to_latency_max_ticks_late(self):
        for latency in (1, 3):
            with self.subTest(latency=latency):
                steps = play(game(7, latency), 400, 2)
                live = [s for s in steps if not s[1]]
                gaps = np.diff([0] + [s[2] for s in live])
                self.assertTrue(((gaps >= SPEED) & (gaps <= SPEED + latency)).all(), gaps)
                # Every delay from 0 to latency_max turns up
                self.assertEqual(set(gaps.tolist()), set(range(SPEED, SPEED + latency + 1)))

    def test_seeded_games_repeat_with_their_delays(self):
        self.assertEqual(play(game(9, 2), 300, 3), play(game(9, 2), 300, 3))
        # Setting the seed after a reset sets the delays' too
        a, b = game(1, 2), game(2, 2)
        a.seed = b.seed = 77
        a.set_game_state_bytes(b.game_state_bytes(), SPEED)
        self.assertEqual(a.latency_seed, b.latency_seed)
        # Another latency seed: other delays, the same start
        c = game(9, 2)
        c.latency_seed ^= 1
        self.assertNotEqual(play(game(9, 2), 300, 3), play(c, 300, 3))

    def test_search_copies_draw_their_own_delays(self):
        env = game(4, 2)
        self.assertNotEqual(env.copy().latency_seed, env.latency_seed)
        self.assertEqual(env.copy(reseed=False).latency_seed, env.latency_seed)
        # The search runs with latency and leaves the real game's coming delays alone
        before = env.latency_seed

        def evaluator(obs, legal):
            return np.zeros(len(obs), dtype=np.float32), np.zeros((len(obs), 5), dtype=np.float32)

        action = int(gumbel_search([env], evaluator, GumbelConfig(num_simulations=16, gumbel_scale=0.0), OBS, 1)[0][0])
        self.assertTrue(env.action_mask()[action])
        self.assertEqual(env.latency_seed, before)

    def test_latency_costs_lives(self):
        # Moving late near the ghosts: over the same seeds and moves, games with latency lose
        # lives sooner on average (the same moves, but the ghosts get extra ticks)
        def steps_alive(latency):
            return np.mean([len(play(game(s, latency), 3000, s)) for s in range(30)])
        self.assertLess(steps_alive(6), steps_alive(0))

    def test_stall_prob_zero_is_bit_identical(self):
        for lat in (0, 8):
            a = game(11, lat)
            b = game(11, lat)
            b.stall_prob, b.stall_min, b.stall_max = 0.0, 24, 120
            self.assertEqual(play(a, 300, 4), play(b, 300, 4))

    def test_two_regime_stalls_hit_both_regimes_and_search_draws_own(self):
        env = game(7, 8)
        env.stall_prob, env.stall_min, env.stall_max = 0.1, 24, 48
        steps = play(env, 400, 5)
        live = [s for s in steps if not s[1]]
        gaps = np.diff([0] + [s[2] for s in live])
        normal = [int(g - SPEED) for g in gaps if g <= SPEED + 8]
        stalls = [int(g - SPEED) for g in gaps if g >= SPEED + 24]
        self.assertTrue(normal and stalls, f"expected both regimes in gaps: {gaps}")
        self.assertTrue(all(0 <= x <= 8 for x in normal))
        self.assertTrue(all(24 <= x <= 48 for x in stalls))
        self.assertEqual(len(normal) + len(stalls), len(gaps))

        # Search with stall_prob > 0 and latency_max == 0 still leaves the real env's latency_seed alone
        s_env = game(4, 0)
        s_env.stall_prob, s_env.stall_min, s_env.stall_max = 0.1, 24, 48
        before = s_env.latency_seed

        def evaluator(obs, legal):
            return np.zeros(len(obs), dtype=np.float32), np.zeros((len(obs), 5), dtype=np.float32)

        action = int(gumbel_search([s_env], evaluator, GumbelConfig(num_simulations=16, gumbel_scale=0.0), OBS, 1)[0][0])
        self.assertTrue(s_env.action_mask()[action])
        self.assertEqual(s_env.latency_seed, before)

    def test_move_log_records_stall_delay_only_when_on(self):
        import json, tempfile
        import alphazero, models, torch

        net = models.PVNetV2(utils.OBS_SHAPE, utils.NUM_ACTIONS).eval()
        with tempfile.TemporaryDirectory() as tmp:
            off_log = os.path.join(tmp, "off.moves")
            on_log = os.path.join(tmp, "on.moves")
            alphazero.evaluate_games(net, torch.device("cpu"), ENV_VERSION, OBS, [8], [1], max_steps=3, move_log=off_log)
            with open(off_log) as f:
                off_hdr = json.loads(f.readline())
            self.assertNotIn("stall_delay", off_hdr)

            utils.set_stall_delay(0.1, 24, 48)
            alphazero.evaluate_games(net, torch.device("cpu"), ENV_VERSION, OBS, [8], [1], max_steps=3, move_log=on_log)
            with open(on_log) as f:
                on_hdr = json.loads(f.readline())
            self.assertEqual(on_hdr["stall_delay"], [0.1, 24, 48])


if __name__ == "__main__":
    unittest.main()
