"""
The lag-level observation channel (PacmanGymConfiguration obs_latency, utils.set_latency_obs,
train_alphazero --latency_obs): an 18th channel with the game's latency_max over the ghosts'
update period, so a network can tell how late its moves land. Off (the default), observations
are the 17 channels exactly as before.

Run from src/: python -m unittest discover -s ../tests -p test_latency_obs.py
"""

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import alphazero  # noqa: E402
import models  # noqa: E402
import utils  # noqa: E402
from alphazero import Example, NetworkEvaluator, TrainingStore, evaluate_games  # noqa: E402
from pacbot_rs import GumbelConfig, PacmanGymConfiguration, gumbel_search  # noqa: E402
from replay_storage import ObsCodec  # noqa: E402
from seeding import random_states  # noqa: E402
from utils import NUM_ACTIONS, OBS_SHAPE  # noqa: E402

SRC = Path(__file__).resolve().parent.parent / "src"
PLAIN = PacmanGymConfiguration({"random_start": False, "random_ticks": True})
WITH_LATENCY = PacmanGymConfiguration({"random_start": False, "random_ticks": True, "obs_latency": True})


class LatencyObsMode:
    """Runs a test with the lag channel on, restoring the mode after."""

    def setUp(self):
        self._saved = os.environ.get("PACBOT_LATENCY_OBS")
        utils.set_latency_obs(True)

    def tearDown(self):
        os.environ.pop("PACBOT_LATENCY_OBS", None)
        if self._saved is not None:
            os.environ["PACBOT_LATENCY_OBS"] = self._saved


class ChannelTests(unittest.TestCase):
    def test_off_is_the_17_channels(self):
        self.assertFalse(utils.latency_obs())
        self.assertEqual(utils.obs_shape(), OBS_SHAPE)
        self.assertEqual(OBS_SHAPE[0], 17)
        self.assertIs(utils.replay_buffer_obs_config(), utils.SINGLE_MODEL_REPLAY_BUFFER_OBS_GYM_CONFIGURATION
                      if utils.single_model() else utils.REPLAY_BUFFER_OBS_GYM_CONFIGURATION)

    def test_the_18th_channel_is_the_latency_over_the_update_period(self):
        for env in random_states(12, seed=50):
            for latency in (0, 3, 8):
                env.latency_max = latency
                plain, extra = env.obs_numpy(PLAIN), env.obs_numpy(WITH_LATENCY)
                self.assertEqual(plain.shape, OBS_SHAPE)
                self.assertEqual(extra.shape, (18, *OBS_SHAPE[1:]))
                np.testing.assert_array_equal(extra[:17], plain)  # the 17 channels unchanged
                # As channel 15 gives the speed: over the ghosts' update period
                period = np.float32(env.ticks_per_step) / plain[15, 0, 0]
                np.testing.assert_allclose(extra[17], latency / period, rtol=1e-6)
                self.assertEqual(len(np.unique(extra[17])), 1)


class StorageTests(LatencyObsMode, unittest.TestCase):
    def obs(self):
        out = []
        for i, env in enumerate(random_states(24, seed=51)):
            env.latency_max = i % 9
            out.append(env.obs_numpy(utils.replay_buffer_obs_config()))
        return torch.from_numpy(np.stack(out))

    def test_the_codec_restores_it_exactly(self):
        obs = self.obs()
        self.assertEqual(obs.shape[1], 18)
        codec = ObsCodec(torch.device("cpu"), latency=True)
        parts = codec.encode(obs)
        self.assertEqual(len(parts), 5)
        self.assertTrue(torch.equal(codec.decode(*parts), obs))
        self.assertEqual(codec.mismatches(), 0)
        # Without it, the parts and their storage are as before
        plain = ObsCodec(torch.device("cpu"))
        self.assertEqual(len(plain.encode(obs[:, :17])), 4)
        self.assertEqual(len(ObsCodec.stores(3, torch.device("cpu"))), 4)

    def test_the_training_store_keeps_it(self):
        obs = self.obs().numpy()
        store = TrainingStore(64, torch.device("cpu"))
        legal = np.ones(NUM_ACTIONS, bool)
        store.add([Example(o, legal, np.full(NUM_ACTIONS, 0.2, np.float32), 0.0) for o in obs])
        batch = store.sample(200)
        self.assertEqual(tuple(batch.obs.shape[1:]), (18, *OBS_SHAPE[1:]))
        stored = {round(float(v), 6) for v in batch.obs[:, 17, 0, 0]}
        self.assertEqual(stored, {round(float(v), 6) for v in obs[:, 17, 0, 0]})


class SearchTests(LatencyObsMode, unittest.TestCase):
    def test_the_search_and_evaluation_give_the_network_18_channels(self):
        shapes = set()

        def evaluator(obs, legal):
            shapes.add(obs.shape[1:])
            return np.zeros(len(obs), np.float32), np.zeros((len(obs), NUM_ACTIONS), np.float32)

        envs = random_states(3, seed=52)
        for e in envs:
            e.latency_max = 4
        gumbel_search(envs, evaluator, GumbelConfig(num_simulations=8, gumbel_scale=0.0), utils.replay_buffer_obs_config(), 0)
        self.assertEqual(shapes, {(18, *OBS_SHAPE[1:])})
        torch.manual_seed(0)
        net = models.MazeGraphPVNet(utils.obs_shape(), NUM_ACTIONS).eval()
        results = evaluate_games(net, torch.device("cpu"), utils.ENV_VERSION, utils.replay_buffer_obs_config(), [8], [1],
                                 search=GumbelConfig(num_simulations=4, gumbel_scale=0.0), max_steps=20)
        self.assertEqual(len(results), 1)


class NetworkTests(LatencyObsMode, unittest.TestCase):
    def test_both_network_kinds_read_the_latency(self):
        env = random_states(1, seed=53)[0]
        obs = []
        for latency in (0, 8):
            env.latency_max = latency
            obs.append(env.obs_numpy(utils.replay_buffer_obs_config()))
        obs = torch.from_numpy(np.stack(obs))
        torch.manual_seed(0)
        graph = models.MazeGraphPVNet(utils.obs_shape(), NUM_ACTIONS).eval()
        self.assertEqual(graph.whole.proj[0].in_features, 13)  # the 12 whole-board features and the latency
        with torch.no_grad():
            whole = graph.embed(obs)[1]
        self.assertFalse(torch.allclose(whole[0], whole[1]))  # (its heads start at zero, so the embedding)
        grid = models.PVNetV2(utils.obs_shape(), NUM_ACTIONS).eval()
        with torch.no_grad():
            features = grid.backbone(obs)  # (its heads start at zero too)
        self.assertFalse(torch.allclose(features[0], features[1]))

    def test_without_it_the_networks_are_as_before(self):
        utils.set_latency_obs(False)
        graph = models.MazeGraphPVNet(utils.obs_shape(), NUM_ACTIONS)
        self.assertEqual(graph.whole.proj[0].in_features, 12)
        self.assertFalse(graph.reader.latency)


class TrainingTests(unittest.TestCase):
    def test_trains_with_the_channel_and_records_it(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = subprocess.run(
                [sys.executable, "-m", "algorithms.train_alphazero", "--no-wandb", "--device", "cpu",
                 "--checkpoint-dir", tmp, "--model", "MazeGraphPVNet", "--num_games", "4", "--num_moves", "160",
                 "--num_simulations", "2", "--min_buffer", "16", "--batch_size", "8", "--max_speed", "8",
                 "--latency_max", "4", "--latency_obs", "true", "--latency_spread", "true",
                 "--clean_game_proportion", "0.5",
                 "--eval_every", "1000000", "--search_eval_every", "1000000", "--checkpoint_every", "160"],
                cwd=SRC, capture_output=True, text=True, timeout=600)
            self.assertEqual(out.returncode, 0, out.stderr[-2000:])
            ck = torch.load(Path(tmp) / "model-latest.ckpt.pt", map_location="cpu", weights_only=False)
            self.assertTrue(utils.checkpoint_latency_obs(ck))
            net = models.MazeGraphPVNet((18, *OBS_SHAPE[1:]), NUM_ACTIONS)
            net.load_state_dict(ck["state_dict"])  # a network of 18 input channels
            with self.assertRaises(RuntimeError):
                models.MazeGraphPVNet(OBS_SHAPE, NUM_ACTIONS).load_state_dict(ck["state_dict"])

    def test_older_checkpoints_have_no_channel(self):
        self.assertFalse(utils.checkpoint_latency_obs({"config": {"model": "MazeGraphPVNet"}}))
        self.assertTrue(utils.checkpoint_latency_obs({"config": {"latency_obs": True}}))


if __name__ == "__main__":
    unittest.main()
