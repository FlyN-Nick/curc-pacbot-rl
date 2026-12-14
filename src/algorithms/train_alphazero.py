"""
AlphaZero-style training with Gumbel search (see alphazero.py and pacbot_rs/src/gumbel.rs).

num_games games are played at once. Each move, every game is searched with num_simulations
simulations through the real game (batched: one network call per simulation wave), the action
the search chooses is played, and the move becomes a training example: the observation, the
search's improved policy (the policy target) and, td_steps moves later, the value target. Each
move of all the games is followed by updates_per_step updates of the network on batches from
the newest buffer_capacity examples. Games start like DQN training's: at a random speed
(4-14 ticks per move), from the normal start or (random_start_proportion of them) a random one,
and end at the first lost life.

Every eval_every moves the network plays fixed-seed games at each speed alone (greedy policy),
and every search_eval_every moves with search too; the best greedy mean is kept as
model-best.ckpt.pt (and with search, model-best-search.ckpt.pt).

SIGTERM or SIGINT saves model-latest.ckpt.pt and exits (128 + signal); --resume continues
from a checkpoint (the training examples are not saved; the store refills).

Run from src/ (single-model observations):
  python -m algorithms.train_alphazero [--no-wandb] [--checkpoint-dir DIR] [--resume CKPT] [--HYPERPARAM VALUE ...]
"""

from __future__ import annotations

import math
import os
import random
import signal
import time
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch
import wandb
from tqdm import tqdm

import models
import utils
from alphazero import (SEARCH_DEFAULTS, SEARCH_RULES, NetworkEvaluator, Targets, TrainingStore, game_progress_key, evaluate_games,
                       losses, puct_temperature, search_config)
from pacbot_rs import gumbel_search
from speed_sampling import SpeedSampler
from utils import ENV_VERSION, NUM_ACTIONS, make_gym, reset_env, training_configuration, training_speeds

HYPERPARAMS = {
    "model": "PVNetV2",
    "num_games": 256,
    "num_simulations": 32,
    "num_moves": 20_000_000,  # moves played in all (num_moves / num_games steps)
    "td_steps": 10,
    "discount": 0.99,
    "reward_scale": 0.02,
    "buffer_capacity": 500_000,
    "min_buffer": 20_000,
    "batch_size": 512,
    "updates_per_step": 2,
    "learning_rate": 3e-4,
    "lr_final_fraction": 0.1,
    "weight_decay": 1e-4,
    "value_loss_weight": 0.25,
    "grad_clip_norm": 10.0,
    "random_start_proportion": 0.25,
    "full_game": False,  # three lives and board after board, as in competition (utils.set_full_game)
    "speed_sampling": "uniform",  # or "equal_moves": each speed in about as many moves (speed_sampling.py)
    "max_speed": 14,  # games at 4..max_speed game ticks per move
    "latency_max": 0,  # 0..N extra ticks on normal moves (0: off)
    "stall_prob": 0.0,  # per-move probability of a longer robot stall (0.0: off)
    "stall_min": 0,  # minimum extra ticks during a robot stall
    "stall_max": 0,  # maximum extra ticks during a robot stall
    "clean_game_proportion": 0.0,  # share of parallel training games with 0 latency/stalls
    # Each delayed game draws its own latency_max, 0..=latency_max, at every new game, so the
    # network sees a spread of delays (False: every delayed game has latency_max)
    "latency_spread": False,
    # The network also sees each game's latency_max, as an 18th observation channel
    # (utils.set_latency_obs), so it can tell how late its moves land. Off: the 17 channels.
    "latency_obs": False,
    # A self-play game this many moves without its score, lives or board changing is cut short
    # (its last moves' value targets bootstrap from the search, as at any other cut): a stalled
    # game would otherwise play on forever. 0: never.
    "stall_moves": 2000,
    "c_visit": 50.0,
    "c_scale": 0.1,
    "search_threads": 1,  # 1 was fastest (see GumbelConfig.threads)
    **SEARCH_DEFAULTS,  # Gumbel search, or --search puct (alphazero.search_config)
    "eval_every": 200_000,  # moves
    "eval_seeds": 2,  # games per speed
    "search_eval_every": 1_000_000,
    "search_eval_seeds": 1,
    "checkpoint_every": 500_000,
}

_exit_signal = 0


def game_latency(latency_max: int, spread: bool, rng: random.Random) -> int:
    """A delayed game's latency_max: the run's, or with latency_spread one drawn from
    0..=latency_max (drawing from rng only then)."""
    return rng.randint(0, latency_max) if spread else latency_max


def _request_exit(signum, _frame) -> None:
    global _exit_signal
    _exit_signal = signum


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--no-wandb", action="store_true")
    parser.add_argument("--checkpoint-dir", default="checkpoints/alphazero")
    parser.add_argument("--resume", metavar="CHECKPOINT", default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--seed", type=int, default=None)
    for name, default in HYPERPARAMS.items():
        kind = utils.parse_bool if isinstance(default, bool) else type(default)
        parser.add_argument(f"--{name}", type=kind, default=default, help="Default: %(default)s")
    args = parser.parse_args()
    if args.search not in SEARCH_RULES:
        parser.error(f"--search must be one of {SEARCH_RULES}")
    try:
        puct_temperature(args.puct_temperature, 0.0)
    except ValueError:
        parser.error('--puct_temperature must be a number or "muzero"')
    if not hasattr(models, args.model) or not models.is_policy_value(getattr(models, args.model)):
        parser.error(f"--model must be a policy and value network (PVNetV2, PVNetV2Wide, MazeGraphPVNet or MazeGraphPVNetWide), got {args.model!r}")
    if args.speed_sampling not in utils.SPEED_SAMPLING_MODES:
        parser.error(f"--speed_sampling must be one of {utils.SPEED_SAMPLING_MODES}")
    if args.max_speed < utils.MIN_SPEED:
        parser.error(f"--max_speed must be at least {utils.MIN_SPEED}")
    if args.latency_max < 0:
        parser.error("--latency_max must be at least 0")
    if not 0.0 <= args.stall_prob <= 1.0:
        parser.error("--stall_prob must be in [0, 1]")
    if args.stall_min < 0 or args.stall_max < args.stall_min:
        parser.error("--stall_min and --stall_max must satisfy 0 <= stall_min <= stall_max")
    if not 0.0 <= args.clean_game_proportion <= 1.0:
        parser.error("--clean_game_proportion must be in [0, 1]")

    utils.set_single_model(True)
    device = utils.select_device(args.device)
    seed = args.seed if args.seed is not None else random.randrange(2**31)
    rng = random.Random(seed)
    torch.manual_seed(seed)

    resumed = torch.load(args.resume, map_location=device, weights_only=False) if args.resume else None
    config = {name: getattr(args, name) for name in HYPERPARAMS}
    if resumed is not None:
        # The run's own settings, except those that only say how long or how fast to run
        # (and defaults for settings added since)
        config = {**config, **resumed["config"],
                  **{k: v for k, v in config.items() if k in ("num_moves", "search_threads")}}
        config.setdefault("stall_moves", 0)  # a run from before stalls were cut: as it was
    run = wandb.init(
        project="pacbot-ind-study", group="alphazero", config={**config, "device": str(device), "seed": seed},
        mode="disabled" if args.no_wandb else "online",
        id=resumed.get("wandb_id") if resumed else None, resume="allow" if resumed else None,
    )
    cfg = wandb.config
    utils.set_speed_sampling(cfg.speed_sampling)
    utils.set_max_speed(cfg.max_speed)
    utils.set_full_game(cfg.full_game)
    utils.set_latency_obs(bool(cfg.latency_obs))
    obs_config = utils.replay_buffer_obs_config()
    checkpoint_dir = Path(args.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    net = getattr(models, cfg.model)(utils.obs_shape(), NUM_ACTIONS).to(device)
    if device.type == "cuda":
        # As in DQN training: cuDNN picks the fastest convolutions for each (fixed) batch
        # shape, and channels-last suits its kernels
        torch.backends.cudnn.benchmark = True
        net = net.to(memory_format=torch.channels_last)
        if getattr(type(net), "FAST_CUDA", False):
            # As in DQN training: models made of matrix products (MazeGraphPVNet) get them in
            # TF32, the precision cuDNN already gives PVNetV2's convolutions
            torch.backends.cuda.matmul.allow_tf32 = True
    print(f"{cfg.model} has {sum(p.numel() for p in net.parameters())} parameters")
    optimizer = torch.optim.AdamW(net.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    step, best, best_search = 0, -math.inf, -math.inf
    if resumed is not None:
        net.load_state_dict(resumed["state_dict"])
        optimizer.load_state_dict(resumed["optimizer"])
        step, best, best_search = resumed["step"], resumed["best"], resumed["best_search"]
        print(f"Resuming from step {step} ({step * cfg.num_games} moves)")

    num_steps = cfg.num_moves // cfg.num_games
    search = search_config(cfg, cfg.num_simulations, explore=True, threads=cfg.search_threads,
                           progress=step / max(num_steps, 1))
    eval_search = search_config(cfg, cfg.num_simulations, explore=False, threads=cfg.search_threads)
    if search.puct:
        print(f"PUCT search: {search}")
    store = TrainingStore(cfg.buffer_capacity, device)
    targets = Targets(cfg.num_games, cfg.td_steps, cfg.discount)
    evaluator = NetworkEvaluator(net, device, max_batch=cfg.num_games)  # one CUDA graph

    speed_sampler = SpeedSampler(rng=rng)  # each game's speed (cfg.speed_sampling, up to cfg.max_speed)

    def reset_config(speed: int):
        # The normal start, or (random_start_proportion of games) a random one
        return training_configuration(speed, random_start=rng.random() < cfg.random_start_proportion)

    has_delay = cfg.latency_max > 0 or (cfg.stall_prob > 0.0 and cfg.stall_max > 0)
    clean_slots = round(cfg.num_games * cfg.clean_game_proportion) if has_delay else cfg.num_games

    def apply_delay(env, delayed: bool) -> None:
        if delayed:
            env.latency_max = game_latency(int(cfg.latency_max), bool(cfg.latency_spread), rng)
            env.stall_prob = float(cfg.stall_prob)
            env.stall_min = int(cfg.stall_min)
            env.stall_max = int(cfg.stall_max)
        else:
            env.latency_max = 0
            env.stall_prob = 0.0
            env.stall_min = 0
            env.stall_max = 0

    game_speeds = [speed_sampler.draw() for _ in range(cfg.num_games)]
    games = [make_gym(reset_config(speed), ENV_VERSION) for speed in game_speeds]
    for i, env in enumerate(games):
        apply_delay(env, has_delay and i >= clean_slots)
    game_moves = [0] * cfg.num_games
    game_progress = [game_progress_key(env) for env in games]  # (score, lives, board): quiet while unchanged
    game_quiet = [0] * cfg.num_games
    stalls_cut = 0

    def learning_rate(at_step: int) -> float:
        t = min(1.0, at_step / max(1, num_steps))
        return cfg.learning_rate * (cfg.lr_final_fraction + (1 - cfg.lr_final_fraction) * 0.5 * (1 + math.cos(math.pi * t)))

    def save(name: str) -> None:
        state = {"state_dict": net.state_dict(), "optimizer": optimizer.state_dict(), "config": dict(cfg),
                 "step": step, "moves": step * cfg.num_games, "best": best, "best_search": best_search,
                 "wandb_id": run.id if run else None, "env_version": ENV_VERSION, "single_model": True,
                 "full_game": bool(cfg.full_game), "latency_obs": bool(cfg.latency_obs)}
        tmp = checkpoint_dir / f".{name}.tmp"
        torch.save(state, tmp)
        os.replace(tmp, checkpoint_dir / name)

    def evaluate(with_search: bool) -> dict:
        seeds = range(1, (cfg.search_eval_seeds if with_search else cfg.eval_seeds) + 1)
        start = time.perf_counter()
        results = evaluate_games(net, device, ENV_VERSION, obs_config, training_speeds(), seeds,
                                 search=eval_search if with_search else None)
        prefix = "search_eval" if with_search else "eval"
        by_speed = {s: [r["score"] for r in results if r["speed"] == s] for s in training_speeds()}
        metrics = {
            f"{prefix}_mean_score": float(np.mean([r["score"] for r in results])),
            f"{prefix}_cleared": float(np.mean([r["cleared"] for r in results])),
            f"{prefix}_pellets_left": float(np.mean([r["pellets_left"] for r in results])),
            f"{prefix}_seconds": time.perf_counter() - start,
            **{f"{prefix}_speed{s}": float(np.mean(v)) for s, v in by_speed.items()},
        }
        if has_delay:
            prev_lat = utils.latency_max()
            prev_stall = utils.stall_delay()
            try:
                utils.set_latency_max(int(cfg.latency_max))
                utils.set_stall_delay(float(cfg.stall_prob), int(cfg.stall_min), int(cfg.stall_max))
                d_results = evaluate_games(net, device, ENV_VERSION, obs_config, training_speeds(), seeds,
                                           search=eval_search if with_search else None)
            finally:
                utils.set_latency_max(prev_lat)
                utils.set_stall_delay(*prev_stall)
            d_mean = float(np.mean([r["score"] for r in d_results]))
            metrics[f"{prefix}_delay_mean_score"] = d_mean
            metrics[f"{prefix}_delay_cleared"] = float(np.mean([r["cleared"] for r in d_results]))
            metrics[f"{prefix}_mix_mean_score"] = 0.5 * (metrics[f"{prefix}_mean_score"] + d_mean)
        return metrics

    signal.signal(signal.SIGTERM, _request_exit)
    signal.signal(signal.SIGINT, _request_exit)

    episode_scores, episode_moves = [], []
    stats = {"policy_loss": [], "value_loss": [], "entropy": [], "grad_norm": []}
    timer = {"search": 0.0, "play": 0.0, "train": 0.0}
    progress = tqdm(range(step, num_steps), initial=step, total=num_steps, smoothing=0.05)
    for step in progress:
        if _exit_signal:
            save("model-latest.ckpt.pt")
            print(f"Stopped by signal {_exit_signal} at step {step}; saved model-latest.ckpt.pt")
            wandb.finish()
            raise SystemExit(128 + _exit_signal)

        # Search and play one move in every game
        t0 = time.perf_counter()
        net.eval()
        if search.puct:
            search.temperature = puct_temperature(cfg.puct_temperature, step / max(num_steps, 1))
        actions, policy, value, network_value, _ = gumbel_search(games, evaluator, search, obs_config, rng.getrandbits(63))
        t1 = time.perf_counter()
        examples = []
        for i, env in enumerate(games):
            obs = env.obs_numpy(obs_config)
            legal = np.array(env.action_mask())
            reward, done = env.step(int(actions[i]))
            game_moves[i] += 1
            examples += targets.add(i, obs, legal, policy[i], float(value[i]), reward * cfg.reward_scale)
            if game_progress_key(env) != game_progress[i]:
                game_progress[i], game_quiet[i] = game_progress_key(env), 0
            else:
                game_quiet[i] += 1
            stalled = not done and cfg.stall_moves and game_quiet[i] >= cfg.stall_moves
            if done or stalled:
                if stalled:
                    examples += targets.cut(i)
                    stalls_cut += 1
                else:
                    examples += targets.end(i)
                episode_scores.append(env.score())
                episode_moves.append(game_moves[i])
                speed_sampler.record(game_speeds[i], game_moves[i])
                game_speeds[i], game_moves[i] = speed_sampler.draw(), 0
                reset_env(env, reset_config(game_speeds[i]))
                if cfg.latency_spread and has_delay and i >= clean_slots:
                    env.latency_max = game_latency(int(cfg.latency_max), True, rng)
                game_progress[i], game_quiet[i] = game_progress_key(env), 0
        store.add(examples)
        t2 = time.perf_counter()

        # Train
        if len(store) >= cfg.min_buffer:
            net.train()
        for group in optimizer.param_groups:
            group["lr"] = learning_rate(step)
        for _ in range(cfg.updates_per_step if len(store) >= cfg.min_buffer else 0):
            policy_loss, value_loss, entropy = losses(net, store.sample(cfg.batch_size))
            loss = policy_loss + cfg.value_loss_weight * value_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(net.parameters(), cfg.grad_clip_norm)
            optimizer.step()
            for k, v in (("policy_loss", policy_loss), ("value_loss", value_loss), ("entropy", entropy), ("grad_norm", grad_norm)):
                stats[k].append(v.detach())
        t3 = time.perf_counter()
        timer["search"] += t1 - t0
        timer["play"] += t2 - t1
        timer["train"] += t3 - t2

        moves = (step + 1) * cfg.num_games
        if (step + 1) % 20 == 0:
            metrics = {"moves": moves, "learning_rate": learning_rate(step), "stored": len(store),
                       "network_value": float(np.mean(network_value)), "search_value": float(np.mean(value)),
                       **{f"seconds_{k}": v for k, v in timer.items()},
                       **{f"speed_weight_{s}": w for s, w in speed_sampler.weights().items()}}
            for k, v in stats.items():
                if v:
                    metrics[k] = torch.stack(v).float().mean().item()
                v.clear()
            timer = dict.fromkeys(timer, 0.0)
            if episode_scores:
                metrics["train_episode_score"] = float(np.mean(episode_scores))
                metrics["train_episode_moves"] = float(np.mean(episode_moves))
                metrics["train_episodes"] = len(episode_scores)
                metrics["train_stalls_cut"] = stalls_cut
                stalls_cut = 0
                episode_scores.clear()
                episode_moves.clear()
            if moves % cfg.eval_every < cfg.num_games * 20:
                metrics.update(evaluate(with_search=False))
                score = metrics.get("eval_mix_mean_score", metrics["eval_mean_score"])
                if score > best:
                    best = score
                    save("model-best.ckpt.pt")
            if moves % cfg.search_eval_every < cfg.num_games * 20:
                metrics.update(evaluate(with_search=True))
                score = metrics.get("search_eval_mix_mean_score", metrics["search_eval_mean_score"])
                if score > best_search:
                    best_search = score
                    save("model-best-search.ckpt.pt")
            if moves % cfg.checkpoint_every < cfg.num_games * 20:
                save("model-latest.ckpt.pt")
                save(f"model-moves{moves:09}.ckpt.pt")
                utils.upload_checkpoint(run, checkpoint_dir / f"model-moves{moves:09}.ckpt.pt")
            wandb.log(metrics, step=moves)
            progress.set_postfix(score=metrics.get("train_episode_score"), stored=len(store))

    step = num_steps
    save("model-latest.ckpt.pt")
    utils.upload_checkpoint(run, checkpoint_dir / "model-latest.ckpt.pt")
    wandb.finish()


if __name__ == "__main__":
    main()
