"""
PacmanGym.anger_fix (on by default): once 20 pellets are left the ghosts are angry and stay in
chase, so the chase/scatter timer must stop at 20. The engine's timer still runs at exactly 20.

Run from src/: python -m unittest discover ../tests
"""

import os
import random
import unittest
from unittest import mock

import utils
from pacbot_rs import PacmanGym

SPEED = 8
STAY = 0
MODE, MODE_STEPS, PELLETS = 3, 4, 35  # places in the server's game state message
SCATTER, CHASE = 1, 2


def game(anger_fix: bool, pellets: int | None = None, mode_steps: int = 3) -> PacmanGym:
    """A game from its start, or with only this many pellets left and the ghosts in chase."""
    env = PacmanGym(utils.speed_configuration(SPEED), seed=1)
    env.anger_fix = anger_fix
    if pellets is not None:
        b = bytearray(env.game_state_bytes())
        b[MODE], b[MODE_STEPS] = CHASE, mode_steps
        left = pellets
        for i in range(PELLETS, PELLETS + 31 * 4):
            for bit in range(8):
                if b[i] >> bit & 1:
                    if left > 0:
                        left -= 1
                    else:
                        b[i] &= ~(1 << bit)
        env.set_game_state_bytes(bytes(b), SPEED)
        assert env.remaining_pellets() == pellets
    return env


def wait(env: PacmanGym, moves: int = 10) -> tuple[int, int]:
    """Pacman waits; then the ghosts' mode and the steps left in it."""
    for _ in range(moves):
        _, done = env.step(STAY)
        assert not done
    b = env.game_state_bytes()
    return b[MODE], b[MODE_STEPS]


class AngerFixTests(unittest.TestCase):
    def test_on_unless_turned_off(self):
        with mock.patch.dict(os.environ):
            os.environ.pop("PACBOT_ANGER_FIX", None)
            self.assertTrue(utils.make_gym(utils.speed_configuration(SPEED), utils.ENV_VERSION).anger_fix)
            os.environ["PACBOT_ANGER_FIX"] = "0"
            self.assertFalse(utils.make_gym(utils.speed_configuration(SPEED), utils.ENV_VERSION).anger_fix)

    def test_timer_stops_at_20_pellets(self):
        self.assertEqual(wait(game(True, pellets=20)), (CHASE, 3))
        self.assertEqual(wait(game(False, pellets=20))[0], SCATTER)

    def test_same_at_other_pellet_counts(self):
        self.assertEqual(wait(game(True, pellets=21))[0], SCATTER)
        self.assertEqual(wait(game(True, pellets=21)), wait(game(False, pellets=21)))
        self.assertEqual(wait(game(True, pellets=19)), (CHASE, 3))
        self.assertEqual(wait(game(True, pellets=19)), wait(game(False, pellets=19)))

    def test_same_games_until_20_pellets(self):
        for seed in range(5):
            rng = random.Random(seed)
            a, b = game(True), game(False)
            for _ in range(100):
                action = rng.choice([i for i, ok in enumerate(a.action_mask()) if ok])
                self.assertEqual(a.step(action), b.step(action))
                self.assertEqual(bytes(a.game_state_bytes()), bytes(b.game_state_bytes()))
                if a.is_done():
                    break


if __name__ == "__main__":
    unittest.main()
