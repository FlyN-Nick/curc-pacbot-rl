# What is this repo?

Reinforcement learning agents that control a robot in the Pacbot competition. Three algorithms are implemented from scratch: **DQN**, **PPO** and **AlphaZero** (Gumbel search, or classic PUCT search). The training and evaluation scripts are in `src/algorithms/` and `src/`. (`src/algorithms/deprecated/` keeps an early PPO, which no longer runs against the current game code, for reference.)

The game environment and other performance-sensitive code, such as the batched Gumbel search, are written in Rust as a Python extension module (`pyo3` and `maturin`), in `pacbot_rs/`.

AlphaZero gives the strongest agents at the moment. On the fixed-seed evaluation (528 games, speeds 4 to 14, 128 search simulations per move), the round-10 AlphaZero network scores about 11,600 on average, against about 10,700 for the best DQN played with the same search.

# Setup

Python 3.11 and newer is supported (3.11–3.14 are checked; Triton currently caps it below 3.15). Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and [Rust](https://www.rust-lang.org/tools/install), then:

```sh
uv python install 3.11
uv sync --python 3.11
uv run --project .. --directory pacbot_rs maturin develop --release   # again after changing Rust code
```

Training logs to [Weights & Biases](https://wandb.ai/) by default; see [W&B setup](docs/wandb.md), or pass `--no-wandb`.

# Training

## AlphaZero

`src/algorithms/train_alphazero.py` trains a policy and value network (`--model PVNetV2`) with Gumbel AlphaZero search through the real game (`pacbot_rs.gumbel_search`, in `pacbot_rs/src/gumbel.rs`): many games are searched at once, one network call per simulation wave, and the network learns the search's improved policy and 10-step returns bootstrapped from the search's value.

```sh
RAYON_NUM_THREADS=4 uv run --project . --directory src python -m algorithms.train_alphazero \
  --checkpoint-dir checkpoints/az1 --speed_sampling equal_moves --max_speed 18
```

- Games start at a random speed, some from random positions, and end at the first lost life or cleared board.
- `--full_game true` trains on full games instead, as in competition: three lives and board after board (`PacmanGym.full_game`).
  - A lost life costs the death penalty, and the game goes on from the respawn with the pellets kept.
  - A cleared board earns the clear bonus, and the next level starts with faster ghosts (the observation's speed channel shows it).
  - The observation is unchanged, so full-game checkpoints play wherever the others do.
- `--speed_sampling equal_moves --max_speed 18` gives each speed from 4 to 18 game ticks per move about the same number of training moves. The default trains on speeds 4 to 14 with the same number of games at each, which gives the slow speeds most of the moves (see `src/speed_sampling.py`).
- `--num_moves` sets the run's length (20M by default). `--num_simulations` sets the search simulations per training move (32 by default).
- `--model PVNetV2Wide` trains a network with twice the channels. `--model MazeGraphPVNet` trains MazeGraphQNet's graph network (the maze's squares as a graph, see `model_package/pacbot_rl_models/maze_graph.py`) as a policy and value network:
  - The policy scores each move from the square it leads to, as MazeGraphQNet scores its Q values.
  - The value comes from Pacman's square, the mean over all squares and the whole-board features.
  - `--model MazeGraphPVNetWide` is the same network twice as wide (96 features a square instead of 48): ~3.8x the parameters and ~2.5x the CPU time.
  - On CUDA its matrix products run in TF32, as in DQN training.
- `--search puct` trains with classic AlphaZero / MuZero search instead of Gumbel's, in the same batched search, for comparison:
  - It selects moves by PUCT, with Q rescaled by the tree's min and max.
  - Training adds Dirichlet noise to the root's prior and plays moves sampled by visit counts. The temperature follows MuZero's schedule (1, then 0.5, then 0.25) unless `--puct_temperature` sets a number.
  - The network learns the root's visit distribution.
  - `--c_puct`, `--c_puct_base`, `--dirichlet_alpha` and `--dirichlet_fraction` set the constants.
  - Checkpoints record the search, so `eval_az_seeds.py` plays each run with the search it trained with.
- **Checkpoints:**
  - It evaluates on fixed-seed games at every speed, with the network alone and with search, and keeps `model-best.ckpt.pt` and `model-best-search.ckpt.pt`.
  - SIGTERM or Ctrl-C saves `model-latest.ckpt.pt`, and `--resume` continues from it.
- `RAYON_NUM_THREADS` sets the search's CPU threads; on a busy machine, fewer is faster.
- Every hyperparameter is a flag: see `HYPERPARAMS` at the top of the script, or `--help`.

## PPO

`src/algorithms/train_ppo.py` trains the same policy and value network as AlphaZero (`--model PVNetV2`) with PPO, on the same games, so the two compare directly. PPO checkpoints play wherever AlphaZero's do: `eval_az_seeds.py` and the bot client, with or without search.

```sh
uv run --project . --directory src python -m algorithms.train_ppo \
  --checkpoint-dir checkpoints/ppo1 --speed_sampling equal_moves --max_speed 18
```

- **Each rollout:** each of `--num_games` games (256) plays `--rollout_steps` moves (128), sampling from the policy over the legal moves.
- **Then training:** `--epochs` passes (4) over the rollout in `--minibatches` (8), with PPO's clipped policy loss (`--clip_range` 0.2), the value loss (`--value_loss_weight` 0.5, optionally clipped with `--value_clip_range`) and an entropy bonus (`--entropy_coef` 0.01).
- **Advantages:** GAE (`--discount` 0.99, `--gae_lambda` 0.95), on rewards scaled by `--reward_scale` (0.02), so the value is in the search's units.
- **Large rollouts:** `--max_chunk N` (off by default) runs each minibatch through the network in pieces of at most N positions and adds up their gradients before the one optimizer step: the same update, with memory for N positions at a time. A minibatch is `num_games * rollout_steps / minibatches` positions, and PVNetV2 keeps about 0.6 MB per position for the backward pass, so `--num_games 1024` (16,384 per minibatch, about 10 GB) fits a 16 GB GPU beside other runs with `--max_chunk 4096`.
- **Shared options:** `--full_game`, `--speed_sampling`, `--max_speed`, the evaluations and checkpoints (`model-best.ckpt.pt`, `model-best-search.ckpt.pt`, `model-latest.ckpt.pt`; `--resume`) work as in AlphaZero training.
- **More:** `--target_kl` stops a rollout's epochs early once the policy has moved that far. Every hyperparameter is a flag (`HYPERPARAMS` at the top of the script, or `--help`).

## DQN

```sh
uv run --project . --directory src python -m algorithms.train_dqn --single-model
```

`--single-model` trains one network that plays the whole game. Without it, a fixed super pellet model takes over when ghosts are close or frightened. `--finetune path/to/checkpoint` starts from a checkpoint, and `--checkpoint-dir` sets where checkpoints go (`./checkpoints/` by default).

`--full_game true` (with `--single-model`) trains on full games, as in competition: three lives and board after board. A lost life costs the death penalty and play goes on, and the in-training evaluations play full games too (up to 40,000 moves; a game counts as cleared once it clears a board). Checkpoints record the setting, so `--eval` replays the same kind of game.

[DQN training](docs/dqn-training.md) covers its other options: actor processes, the replay buffer, several trainings on one machine, bfloat16 and the hyperparameters. On a machine several people train on, start runs with [`pacbot-train`](docs/shared-machine.md).

## MuZero, EfficientZero, Gumbel MuZero and Stochastic MuZero

These are trained with [LightZero](https://github.com/opendilab/LightZero) on our game, in their own locked environment (`lightzero/`, Linux and macOS); see [the MuZero family](docs/muzero.md).

## Environment versions

Checkpoints record the version of the environment rules they were trained with as `env_version` (see `LATEST_ENV_VERSION` in `pacbot_rs/src/env.rs`); checkpoints without it are version 1. The evaluation scripts, `--eval` and the bot client use each checkpoint's version, so older checkpoints keep the rules they were trained with. When changing rules that affect what the agent sees or which model plays, add a new version instead of changing an old one.

# Evaluating

`src/eval_az_seeds.py` plays the same fixed-seed games (seeds 1 to N at every speed) with each checkpoint, with search, and writes one CSV row per game. It needs an NVIDIA GPU. It plays AlphaZero checkpoints with their network, and DQN checkpoints with their Q values driving the same search.

```sh
cd src
PYTHONPATH=.:../model_package ../.venv/bin/python eval_az_seeds.py 48 results.csv \
  checkpoints/az1/model-latest.ckpt.pt:128 checkpoints/dqn1/q_net-best.ckpt.pt:128:0.3
```

- Each checkpoint is written as `PATH:SIMULATIONS[:TEMPERATURE]`. The temperature applies to DQN priors and defaults to 0.1; 0.3 worked best.
- `PACBOT_FULL_GAME=1` plays every game as a full game, adding `boards` (boards cleared) and `lives` (lives left) columns.
- `PACBOT_LATENCY_MAX=N` plays every game with latency: before each move, a random 0 to N extra game ticks (1 tick is about 42 ms) with Pacman still on his square while the ghosts move, as when the robot carries a move out late. Each game's delays come from its seed, and the search draws its own, so it can't see the real game's coming delays. 0, the default, adds none: games are exactly as without it. `PACBOT_STALL_PROB`, `PACBOT_STALL_MIN`, and `PACBOT_STALL_MAX` add an occasional longer robot stall (`stall_min..=stall_max` ticks instead of `0..=N` with probability `stall_prob` per move); `0` (default) leaves games bit-identical.
- `PACBOT_ANGER_FIX=0` (default 1, for training and scoring alike) plays by the server's old rule, where the chase/scatter timer still ran at exactly 20 pellets: Pacman could wait there for scatter, eat one more pellet, and keep the angry ghosts in scatter ([fix for the server](https://github.com/Pacbot-Competition/Pacbot-2/pull/22)). By default the timer stops at 20 pellets, so the ghosts chase from there on. Scores from before this option used the old rule.
- `PACBOT_SEARCH_LATENCY_MAX=N` and `PACBOT_SEARCH_STALL=PROB,MIN,MAX` (scoring): the delays the search assumes, in place of the games' own (`evaluate_games(search_delay=...)`). By default the search's copies of a game carry its delays, so a search under `PACBOT_LATENCY_MAX=8` expects them; `PACBOT_SEARCH_LATENCY_MAX=0` scores a bot whose search assumes the robot moves on time, as the bot plays without a latency setting. The games keep their delays either way. Unset (the default), scoring is exactly as before.
- Stalls: each row says whether the game stalled (`stalled`: 1,000 moves in which its score, lives and board didn't change), its longest such stretch (`longest_quiet`), the move its first stall began on (`stall_start`), and whether a stall ended it (`stall_ended`). A game ends once it goes `PACBOT_STALL_END` moves (default 2,000) without one changing, since a stalled robot scores nothing more in a match. `PACBOT_STALL_END=0` plays every game to its end.
- `PACBOT_CPU_TAIL=N` (default 16): once N or fewer games are still playing, the search runs on the CPU, which is faster than a busy GPU for a handful of games. 0 keeps it on the GPU.
- `PACBOT_LEAF_BATCH=N` (default 1): each game runs N simulations per network call (`GumbelConfig.leaf_batch`), as the bot can, playing one game, to evaluate several states a call. 1 is the exact sequential search; with more, a call's later simulations can't see its earlier ones' results (they count as visits, steering them elsewhere), so it is a different search, to be judged by its scores. On one game with the graph network, 4 a call made 128 simulations about 1.8x faster on a CPU; 8 was no faster than 4.
- Budgets per speed: in place of a number of simulations, `CKPT:NAME` plays each game with the simulations its speed gets in budget NAME, from `budgets.json` in the checkpoints folder (or `PACBOT_BUDGETS`): `{"NAME": {"sims": {"4": 105, ..., "14": 475}, "leaf_batch": 8}}`, where `leaf_batch` is a number or `"waves:W"` (simulations ÷ W, between 1 and 16, keeping at least W waves). This scores a network at what a machine (the competition laptop) can run in a move's time; the games still share each wave's network call.
- `search_timing.py` measures how many simulations a network can afford per move on a machine (e.g. the competition laptop), the way the bot searches: one game, one search per move, with idle gaps between moves; `--leaf-batch`, `--threads` and `--device mps` compare settings.
- `src/game_report.py` plays the same seeded games without search and reports how each one ends, and what was going on just before a lost life.

To watch a checkpoint play in the terminal:

```sh
uv run --project . --directory src python -m algorithms.train_dqn --eval best_checkpoints/urlriljg/q_net-iter0619000.ckpt.pt
```
