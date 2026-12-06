"""
Shared by the tests: the random test games, seeded so a run can't draw a different set (a test
that passes only on most draws fails now and then in CI), and the switches CI uses.

PACBOT_TEST_SEED=k (default 0, the seeds as written) moves every seed that goes through
seed_for to another, fixed for each k. The weekly flaky-test check runs the suite with a few,
so a test that only passes for the seeds it was written with shows up there, not in a PR.

PACBOT_TEST_NO_MPS=1 leaves the Apple GPU (MPS) out, as CI's main run does: GitHub's macOS
runners' GPU now and then fails on its own ("command buffer exited with error status"), so CI
runs the MPS tests apart, with one retry.
"""

import os
import random

import torch

import utils
from utils import NUM_ACTIONS

SEED_OFFSET = int(os.environ.get("PACBOT_TEST_SEED", "0"))

USE_MPS = torch.backends.mps.is_available() and not os.environ.get("PACBOT_TEST_NO_MPS")


def seed_for(base: int) -> int:
    """`base`, or with PACBOT_TEST_SEED set, another seed for it (the same in every run)."""
    if SEED_OFFSET == 0:
        return base
    return random.Random(f"{base}/{SEED_OFFSET}").randrange(2**63)


def random_states(n: int, seed: int = 0, max_moves: int = 300):
    """Games played a random number of random legal moves from the start, at random speeds. Each
    game is seeded too (frightened ghosts move at random), so they are the same states every run."""
    rng = random.Random(seed_for(seed))
    states = []
    while len(states) < n:
        env = utils.make_gym(utils.speed_configuration(rng.randint(4, 14)), utils.ENV_VERSION,
                             seed=rng.randrange(2**63))
        for _ in range(rng.randint(0, max_moves)):
            mask = env.action_mask()
            _, done = env.step(rng.choice([a for a in range(NUM_ACTIONS) if mask[a]]))
            if done:
                break
        if not env.is_done():
            states.append(env)
    return states
