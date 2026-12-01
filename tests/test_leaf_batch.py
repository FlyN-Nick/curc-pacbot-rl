"""
GumbelConfig.leaf_batch: each wave of the search runs up to that many simulations in every game
before one network call evaluates their leaves, so a bot playing one game evaluates several
states a call. 1 (the default) is the exact sequential search.

Run from src/: python -m unittest discover ../tests
"""

import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from test_alphazero import OBS_CONFIG, deadly_states, lookahead_value, random_states, uniform  # noqa: E402

import alphazero  # noqa: E402
import utils  # noqa: E402
from pacbot_rs import GumbelConfig, gumbel_search  # noqa: E402
from utils import NUM_ACTIONS  # noqa: E402


def counting(calls):
    def evaluate(obs, legal):
        calls.append(obs.shape[0])
        return uniform(obs, legal)
    return evaluate


def pseudo_network(obs, legal):
    """A fixed function of the observation: values and policies that differ between states."""
    flat = obs.reshape(len(obs), -1)
    w = np.random.default_rng(0).normal(size=(flat.shape[1], 6)).astype(np.float32) * 0.01
    out = flat @ w
    return np.tanh(out[:, 0]).astype(np.float32), (3 * out[:, 1:]).astype(np.float32)


class LeafBatchTests(unittest.TestCase):
    def test_off_by_default(self):
        self.assertEqual(GumbelConfig().leaf_batch, 1)
        with self.assertRaises(ValueError):
            GumbelConfig(leaf_batch=0)

    def test_one_is_the_sequential_search_exactly(self):
        envs = random_states(8, seed=21)
        for puct in (False, True):
            for gumbel_scale in (0.0, 1.0):
                default = GumbelConfig(num_simulations=24, gumbel_scale=gumbel_scale, puct=puct)
                one = GumbelConfig(num_simulations=24, gumbel_scale=gumbel_scale, puct=puct, leaf_batch=1)
                for x, y in zip(gumbel_search(envs, pseudo_network, default, OBS_CONFIG, 3),
                                gumbel_search(envs, pseudo_network, one, OBS_CONFIG, 3)):
                    self.assertTrue(np.array_equal(x, y))

    def test_one_game_evaluates_a_wave_of_leaves_per_call(self):
        env = random_states(1, seed=8)[0]
        for sims, batch in ((16, 4), (10, 4), (5, 8), (7, 1)):
            calls = []
            gumbel_search([env], counting(calls), GumbelConfig(num_simulations=sims, leaf_batch=batch), OBS_CONFIG, 0)
            waves = -(-sims // batch)
            self.assertEqual(calls[0], 1)  # the root
            self.assertLessEqual(len(calls) - 1, waves)
            self.assertTrue(all(n <= min(batch, sims) for n in calls[1:]), calls)
            self.assertLessEqual(sum(calls[1:]), sims)

    def test_many_games_share_each_call(self):
        envs = random_states(6, seed=9)
        calls = []
        gumbel_search(envs, counting(calls), GumbelConfig(num_simulations=12, leaf_batch=4), OBS_CONFIG, 0)
        self.assertLessEqual(len(calls) - 1, 3)
        self.assertTrue(all(n <= 6 * 4 for n in calls[1:]))
        self.assertGreater(max(calls[1:]), 6)  # several leaves a game in a call

    def test_outputs_are_well_formed_and_games_unchanged(self):
        envs = random_states(10, seed=10)
        before = [e.game_state_bytes() for e in envs]
        for puct in (False, True):
            for batch in (2, 4, 8, 64):
                config = GumbelConfig(num_simulations=16, gumbel_scale=0.0, puct=puct, leaf_batch=batch)
                actions, policy, value, _, q = gumbel_search(envs, pseudo_network, config, OBS_CONFIG, 7)
                self.assertEqual([e.game_state_bytes() for e in envs], before)
                for i, env in enumerate(envs):
                    legal = np.array(env.action_mask())
                    self.assertTrue(legal[actions[i]])
                    self.assertAlmostEqual(float(policy[i].sum()), 1.0, places=5)
                    self.assertTrue((policy[i][~legal] == 0).all())
                    self.assertTrue((q[i][~legal] == 0).all())
                self.assertTrue(np.isfinite(value).all())
                # Repeatable
                again = gumbel_search(envs, pseudo_network, config, OBS_CONFIG, 7)
                self.assertTrue(np.array_equal(actions, again[0]))

    def test_still_avoids_a_move_that_loses_a_life(self):
        # As GumbelSearchTests' test against exhaustive lookahead, with 4 simulations a call. (64
        # simulations: at 32, one case of 12 picked a safe move 0.35 below the best, as a wave's
        # later simulations can't see its earlier ones' results; serial and batched agree at 64)
        cases = deadly_states(8, seed=5)
        self.assertGreaterEqual(len(cases), 4, "not enough deadly states found")
        envs = [env for env, _ in cases]
        config = GumbelConfig(num_simulations=64, gumbel_scale=0.0, max_depth=3, leaf_batch=4)
        actions, _, _, _, _ = gumbel_search(envs, uniform, config, OBS_CONFIG, 1)
        avoided = 0
        for i, (env, deadly) in enumerate(cases):
            true = {a: lookahead_value(env, a, depth=3) for a in range(NUM_ACTIONS) if env.action_mask()[a]}
            self.assertGreaterEqual(true[int(actions[i])], max(true.values()) - 0.3, (true, int(actions[i])))
            if max(v for a, v in true.items() if a not in deadly) > max(true[a] for a in deadly) + 1.0:
                self.assertNotIn(int(actions[i]), deadly)
                avoided += 1
        self.assertGreaterEqual(avoided, 2)

    def test_scoring_setting_and_move_log(self):
        cfg = {"discount": 0.99, "reward_scale": 0.02, "c_visit": 50.0, "c_scale": 0.1}
        self.assertEqual(alphazero.search_config(cfg, 8, explore=False).leaf_batch, 1)
        self.assertEqual(alphazero.search_config(cfg, 8, explore=False, leaf_batch=4).leaf_batch, 4)
        # A move log's header names leaf_batch only when it isn't 1, so older logs still match
        self.assertNotIn("leaf_batch", alphazero._search_repr(GumbelConfig(num_simulations=8)))
        self.assertIn("leaf_batch: 4", alphazero._search_repr(GumbelConfig(num_simulations=8, leaf_batch=4)))
        import torch

        class Stay(torch.nn.Module):
            def forward(self, obs):
                logits = torch.zeros(obs.shape[0], NUM_ACTIONS)
                logits[:, 0] = 10.0
                return logits, torch.zeros(obs.shape[0])

        with tempfile.TemporaryDirectory() as tmp:
            log = os.path.join(tmp, "moves")
            kw = dict(max_steps=40, move_log=log)
            obs = utils.replay_buffer_obs_config()
            cpu = torch.device("cpu")
            batched = GumbelConfig(num_simulations=8, gumbel_scale=0.0, leaf_batch=4)
            first = alphazero.evaluate_games(Stay(), cpu, utils.ENV_VERSION, obs, [8], range(1, 3), search=batched, **kw)
            self.assertIn("leaf_batch: 4", open(log).readline())
            self.assertEqual(alphazero.evaluate_games(Stay(), cpu, utils.ENV_VERSION, obs, [8], range(1, 3),
                                                      search=batched, **kw), first)


class PerGameBudgetTests(unittest.TestCase):
    def test_per_game_values_equal_to_the_config_change_nothing(self):
        envs = random_states(5, seed=31)
        config = GumbelConfig(num_simulations=12, gumbel_scale=0.0, leaf_batch=2)
        plain = gumbel_search(envs, pseudo_network, config, OBS_CONFIG, 4)
        given = gumbel_search(envs, pseudo_network, config, OBS_CONFIG, 4, num_simulations=[12] * 5, leaf_batch=[2] * 5)
        for x, y in zip(plain, given):
            self.assertTrue(np.array_equal(x, y))

    def test_each_game_searches_with_its_own_budget(self):
        envs = random_states(3, seed=32)
        config = GumbelConfig(num_simulations=99, gumbel_scale=0.0)
        sims, batches = [8, 20, 3], [1, 4, 2]
        actions, policy, *_ = gumbel_search(envs, pseudo_network, config, OBS_CONFIG, 6, num_simulations=sims, leaf_batch=batches)
        # The first game (index 0, so the same random numbers) searches as it would alone
        alone = gumbel_search(envs[:1], pseudo_network, GumbelConfig(num_simulations=8, gumbel_scale=0.0), OBS_CONFIG, 6)
        self.assertEqual(actions[0], alone[0][0])
        np.testing.assert_allclose(policy[0], alone[1][0], rtol=1e-4, atol=1e-6)  # (rounding differs by batch)
        # Waves: as many as the slowest game needs (8 one at a time), each call at most 1 + 4 + 2 states
        calls = []
        gumbel_search(envs, counting(calls), config, OBS_CONFIG, 6, num_simulations=sims, leaf_batch=batches)
        self.assertLessEqual(len(calls) - 1, 8)
        self.assertTrue(all(n <= 7 for n in calls[1:]))
        self.assertLessEqual(sum(calls[1:]), sum(sims))
        for bad in (dict(num_simulations=[8, 8]), dict(num_simulations=[8, 0, 8]), dict(leaf_batch=[1, 1, 0])):
            with self.assertRaises(ValueError):
                gumbel_search(envs, uniform, config, OBS_CONFIG, 0, **bad)

    def test_leaf_batch_rules(self):
        self.assertEqual(alphazero.leaf_batch_for(100, 8), 8)
        self.assertEqual(alphazero.leaf_batch_for(5, 8), 5)
        self.assertEqual(alphazero.leaf_batch_for(100, None, 3), 3)
        self.assertEqual([alphazero.leaf_batch_for(n, "waves:16") for n in (8, 40, 128, 512)], [1, 2, 8, 16])
        for bad in (0, "waves:0"):
            with self.assertRaises(ValueError):
                alphazero.leaf_batch_for(64, bad)

    def test_scoring_with_simulations_per_speed(self):
        import torch
        net = torch.nn.Module()

        def play(**kw):
            return alphazero.evaluate_games(net, torch.device("cpu"), utils.ENV_VERSION, utils.replay_buffer_obs_config(),
                                            [6, 10], range(1, 3), search=GumbelConfig(num_simulations=8, gumbel_scale=0.0),
                                            evaluator=pseudo_network, max_steps=30, **kw)

        # The same simulations at every speed: exactly the plain evaluation
        self.assertEqual(play(sims_by_speed={6: 8, 10: 8}), play())
        with tempfile.TemporaryDirectory() as tmp:
            log = os.path.join(tmp, "moves")
            budgeted = play(sims_by_speed={6: 4, 10: 16}, leaf_batch_rule="waves:4", move_log=log)
            header = open(log).readline()
            self.assertIn('"sims_by_speed": {"10": 16, "6": 4}', header)
            self.assertIn('"leaf_batch_rule": "waves:4"', header)
            self.assertEqual(play(sims_by_speed={6: 4, 10: 16}, leaf_batch_rule="waves:4", move_log=log), budgeted)
        self.assertEqual(len(budgeted), 4)


if __name__ == "__main__":
    unittest.main()
