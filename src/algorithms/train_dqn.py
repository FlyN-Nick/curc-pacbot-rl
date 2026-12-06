from argparse import ArgumentParser
from contextlib import nullcontext
import copy
import math
import itertools
import json
import statistics
from pathlib import Path
import os
import shutil
import signal
import sys
import time
import numpy as np

import torch
import torch.nn.functional as F
import wandb
from tqdm import tqdm


from pacbot_rs import PacmanGym


_exit_requested = False
_exit_signal = 0

# A run stopped by Ctrl-C (SIGINT) or SIGTERM (kill PID, the launcher's stop and pause) saves
# a checkpoint and its replay memory at the start of the next iteration, then exits with
# 128 + the signal number. Resumed with --finetune from that checkpoint, it continues where it
# stopped, with the same replay memory and target network (see save_replay / load_replay).
def _request_exit(signum, frame):
    global _exit_requested, _exit_signal
    _exit_requested = True
    _exit_signal = signum
    print("\nExit requested — saving checkpoint and replay memory before stopping...")


def replay_path() -> Path:
    return Path(args.checkpoint_dir) / "replay.pt"


def save_replay(storage: "ReplayStorage", iter_num: int) -> None:
    start = time.perf_counter()
    atomic_torch_save({"iter_num": iter_num, "storage": storage.state_dict()}, replay_path())
    print(f"Replay memory saved ({len(storage)} transitions, "
          f"{replay_path().stat().st_size / 2**20:.0f} MiB, {time.perf_counter() - start:.0f}s)")


def load_replay(storage: "ReplayStorage") -> None:
    """Restores the replay memory a stopped run saved, if it was saved with the checkpoint
    this run resumes from; then deletes it, as it's out of date once training continues."""
    path = replay_path()
    if not (args.finetune and path.exists()):
        return
    saved = torch.load(path, map_location="cpu", weights_only=False)
    if saved["iter_num"] != resume_iter:
        print(f"Not restoring {path}: saved at iter {saved['iter_num']}, resuming at {resume_iter}")
        return
    storage.load_state_dict(saved["storage"])
    del saved
    path.unlink()
    print(f"Restored the replay memory ({len(storage)} transitions) from {path}")


def best_eval_kind() -> str:
    """How the best checkpoint's score was measured, kept in checkpoints."""
    games = args.candidate_games_per_speed
    return "speeds" if games == 1 else f"speeds x{games}"


def atomic_torch_save(obj, path: Path) -> None:
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.rename(path)

import models
from policies import EpsilonGreedy, MaxQPolicy
from replay_buffer import ReplayBuffer
from replay_storage import ReplayStorage
from dqn_update import EagerUpdate, GraphedUpdate, set_capturable, set_learning_rate
from timing import time_block
from utils import lerp, reset_env, step_env_until_done, step_env_once, select_device, OBS_SHAPE, NUM_ACTIONS, DETERMINISTIC_START_CONFIGURATION, ENV_VERSION, checkpoint_env_version, checkpoint_single_model, set_single_model, single_model, make_gym, checkpoint_ghost_next_obs, set_ghost_next_obs, ghost_next_obs, checkpoint_full_game, set_full_game, full_game, training_speeds, NORMAL_SPEED, set_speed_sampling, set_max_speed, SPEED_SAMPLING_MODES, MIN_SPEED
import parallel_training


# Everything that runs the script is under this guard: worker processes (see
# parallel_training) re-import this module, and must only get its definitions.
if __name__ == "__main__":
    _hyperparams_path = Path(__file__).parent / "hyperparams.json"
    hyperparam_defaults: dict = json.loads(_hyperparams_path.read_text())

    parser = ArgumentParser()
    parser.add_argument("--eval", metavar="CHECKPOINT", default=None)
    parser.add_argument(
        "--playback-tick-rate", type=float, default=24,
        help="Simulated game ticks per second in the terminal viewer (default: 24)",
    )
    parser.add_argument("--finetune", metavar="CHECKPOINT", default=None)
    parser.add_argument("--no-wandb", action="store_true")
    parser.add_argument("--no-eval", action="store_true")
    parser.add_argument("--checkpoint-dir", default="checkpoints")
    parser.add_argument("--device", default=None)
    parser.add_argument("--save-legacy-checkpoint", action="store_true")
    parser.add_argument(
        "--single-model", action="store_true",
        help="Train one network that plays the whole game, without the fixed super pellet model",
    )
    parser.add_argument("--timing", action="store_true", help="Print how long each part of every iteration takes")
    parser.add_argument(
        "--no-cuda-graph", action="store_true",
        help="On CUDA, run each update eagerly instead of replaying it as a CUDA graph",
    )
    parser.add_argument(
        "--no-compile", action="store_true",
        help="Don't torch.compile models that ask for it (FAST_CUDA, e.g. MazeGraphQNet) on CUDA",
    )
    parser.add_argument(
        "--bf16", choices=["none", "update", "all"], default="none",
        help="Run the network's convolutions and matrix products in bfloat16 on a CUDA GPU: "
        "'update' for the gradient pass only, 'all' for the target passes too. Faster, but "
        "rounds those results to ~0.4%% (TF32, the default for convolutions, rounds to "
        "~0.05%%). Weights, optimizer, loss and game play stay in float32. Default: %(default)s",
    )
    cpus = os.cpu_count() or 1
    # On Apple Silicon, single-threaded actors were fastest: on an M2 Max, 4 actors plus 3
    # evaluation workers and the training process fill the 8 performance cores
    apple_gpu = torch.backends.mps.is_available()
    parser.add_argument(
        # Actors' inference is compute-bound, so hyperthreads add little: about one 2-thread
        # actor per 2 physical cores (4 on an 8-core/16-thread CPU) was fastest
        "--num-actors", type=int, default=max(1, min(4, cpus // 3 if apple_gpu else cpus // 4)),
        help="Processes that collect experience on the CPU while this one trains "
        "(0: collect here, between updates, as before). Default for this machine: %(default)s",
    )
    parser.add_argument(
        "--actor-threads", type=int, default=1 if apple_gpu else 2,
        help="CPU threads per actor process. Default: %(default)s",
    )
    parser.add_argument(
        "--eval-workers", type=int, default=3 if cpus >= 12 else 1,
        help="Processes that play the evaluation games on the CPU in the background "
        "(0: play them here, blocking training, as before). Default for this machine: %(default)s",
    )
    def parse_bool(text: str) -> bool:
        # type=bool would make any non-empty string, "false" included, True
        if text.lower() in ("true", "1", "yes"):
            return True
        if text.lower() in ("false", "0", "no"):
            return False
        raise ValueError(text)

    for name, default_value in hyperparam_defaults.items():
        parser.add_argument(
            f"--{name}",
            type=parse_bool if isinstance(default_value, bool) else type(default_value),
            default=default_value,
            help="Default: %(default)s",
        )
    args = parser.parse_args()
    if not math.isfinite(args.playback_tick_rate) or args.playback_tick_rate <= 0:
        parser.error("--playback-tick-rate must be a finite number greater than zero")
    # Before any actor or evaluation process starts, so they inherit it (--eval uses the checkpoint's)
    set_single_model(args.single_model)
    set_ghost_next_obs(args.ghost_next_obs)
    # Full games (three lives, board after board): only in single-model mode, as the fixed super
    # pellet model of the two-model mode was trained on games that end at the first lost life
    if args.full_game and not args.single_model:
        parser.error("--full_game true needs --single-model")
    set_full_game(args.full_game)
    if args.speed_sampling not in SPEED_SAMPLING_MODES:
        parser.error(f"--speed_sampling must be one of {SPEED_SAMPLING_MODES}")
    if args.max_speed < MIN_SPEED:
        parser.error(f"--max_speed must be at least {MIN_SPEED}")
    set_speed_sampling(args.speed_sampling)
    set_max_speed(args.max_speed)
    if args.random_start_proportion > 0 and not args.single_model:
        parser.error("--random_start_proportion needs --single-model")
    if args.random_pellet_removal and args.random_start_proportion == 0:
        parser.error("--random_pellet_removal applies to random starts: set --random_start_proportion")
    if not 0 < args.lr_final_fraction <= 1:
        parser.error("--lr_final_fraction must be in (0, 1]")
    if args.epsilon_near_ghost > 1:
        parser.error("--epsilon_near_ghost must be at most 1 (or negative: off)")
    if args.near_ghost_radius < 1:
        parser.error("--near_ghost_radius must be at least 1")
    if not hasattr(models, args.model):
        parser.error(f"Invalid --model: {args.model!r} (must be a class in models.py)")

    if not args.timing:
        time_block = nullcontext
    device = select_device(args.device)
    print(f"Using device: {device}")
    if args.bf16 != "none":
        if device.type != "cuda":
            parser.error("--bf16 needs a CUDA device")
        print(f"bfloat16: {args.bf16}")
    if not args.eval:
        print(f"Actors: {args.num_actors} ({args.actor_threads} threads each), "
              f"evaluation workers: {args.eval_workers}")


    reward_scale: float = args.reward_scale
    # Prepare wandb init kwargs. We may want to resume an existing run when finetuning from
    # a checkpoint that recorded its wandb run id.
    wandb_init_kwargs = dict(
        project="pacbot-ind-study",
        tags=["DQN"] + (["finetuning"] if args.finetune else []),
        config={
            "device": str(device),
            "bf16": args.bf16,
            "single_model": args.single_model,
            **{name: getattr(args, name) for name in hyperparam_defaults.keys()},
        },
        mode="disabled" if args.eval or args.no_wandb else "online",
    )

    # If finetuning from a checkpoint, try to read a metadata checkpoint to obtain the
    # original wandb run id so we can resume the run instead of creating a new one.
    if args.finetune and not (args.eval or args.no_wandb):
        try:
            ckpt_path = Path(args.finetune)
            if ckpt_path.exists():
                # Attempt to load as a metadata dict first (recommended). If it's a legacy
                # full-model .pt, torch.load will still return a Module instance and we
                # won't find metadata.
                data = torch.load(ckpt_path, map_location="cpu")
                if isinstance(data, dict) and "wandb_run_id" in data:
                    wandb_init_kwargs.update({"id": data.get("wandb_run_id"), "resume": "allow"})
                    print(f"Will resume wandb run id {data.get('wandb_run_id')} from checkpoint {ckpt_path}")
        except Exception:
            # Don't block training just because metadata couldn't be read; fall back to
            # starting a new run.
            pass

    wandb.init(**wandb_init_kwargs)


    # Initialize the Q network.
    model_class = getattr(models, wandb.config.model)
    q_net = model_class(OBS_SHAPE, NUM_ACTIONS).to(device)
    print(f"q_net has {sum(p.numel() for p in q_net.parameters())} parameters")
    if device.type == "cuda":
        # Faster convolutions at the same precision: cuDNN times its algorithms once for each
        # (fixed) batch shape and keeps the fastest, and channels-last suits its kernels.
        torch.backends.cudnn.benchmark = True
        q_net = q_net.to(memory_format=torch.channels_last)
        if getattr(model_class, "FAST_CUDA", False):
            # Models made of matrix products (no convolutions) get them in TF32, the precision
            # cuDNN already gives QNetV2's convolutions (~0.05%), instead of full float32
            torch.backends.cuda.matmul.allow_tf32 = True

    # variables used when resuming from a checkpoint (finetuning)
    resume_iter = 0
    resume_epsilon = 0
    resume_optimizer_state = None
    resume_target_state = None
    resume_best_eval_score = -float("inf")
    if args.finetune:
        # Load checkpoint. Support two formats:
        # 1) metadata dict: {
        #      "state_dict": ..., "wandb_run_id": "<id>", "iter_num": int, "config": {...}
        #    }
        # 2) legacy: a full torch-saved Module instance.
        ckpt_path = Path(args.finetune)
        if ckpt_path.exists():
            loaded = torch.load(ckpt_path, map_location=device, weights_only=False)
            if isinstance(loaded, dict) and "state_dict" in loaded:
                print(f"Finetuning from checkpoint metadata {args.finetune}")
                q_net.load_state_dict(loaded["state_dict"])  # type: ignore[arg-type]
                # If the checkpoint recorded the training iteration or epsilon, record
                # them so we can resume training exactly where it left off.
                resume_iter = int(loaded.get("iter_num", 0))
                resume_epsilon = loaded.get("epsilon", None)
                resume_optimizer_state = loaded.get("optimizer_state_dict", None)
                # Saved when a run is stopped (see _request_exit)
                resume_target_state = loaded.get("target_state_dict", None)
                if loaded.get("best_eval_kind") == best_eval_kind():
                    # Scores from other evaluations (a single game, or another number of
                    # games per speed) aren't comparable
                    resume_best_eval_score = float(loaded.get("best_eval_score", -float("inf")))
                if checkpoint_single_model(loaded) != args.single_model:
                    raise SystemExit(
                        f"--finetune checkpoint was trained {'with' if checkpoint_single_model(loaded) else 'without'} "
                        "--single-model; pass the same setting"
                    )
                if checkpoint_ghost_next_obs(loaded) != args.ghost_next_obs:
                    raise SystemExit(
                        f"--finetune checkpoint was trained with --ghost_next_obs {checkpoint_ghost_next_obs(loaded)}; "
                        "pass the same setting"
                    )
                if checkpoint_full_game(loaded) != args.full_game:
                    print(f"Checkpoint was trained {'on' if checkpoint_full_game(loaded) else 'without'} full games; "
                          f"finetuning continues with --full_game {args.full_game}")
                if checkpoint_env_version(loaded) != ENV_VERSION:
                    print(f"Checkpoint was trained with environment version {checkpoint_env_version(loaded)}; "
                          f"finetuning continues with version {ENV_VERSION}")
                ckpt_wandb_id = loaded.get("wandb_run_id")
                if ckpt_wandb_id:
                    print(f"Loaded checkpoint was created by wandb run id: {ckpt_wandb_id}")
            else:
                # Legacy checkpoint saved as full model.
                print(f"Finetuning from parameters from legacy checkpoint {args.finetune}")
                q_net = loaded
        else:
            raise FileNotFoundError(f"--finetune checkpoint not found: {args.finetune}")


def evaluate_episode(max_steps: int | None = None) -> tuple[int, int, bool, int, int, int, float]:
    """
    Performs a single evaluation episode.

    Returns (score, total_steps, is_board_cleared, pellets_start, pellets_end, purgatory_pellets, ghost_proximities).
    """
    return parallel_training.evaluate_episode(q_net, device, ENV_VERSION, max_steps=max_steps)


def eval_metrics(result: tuple) -> dict:
    """Metrics to log for an evaluate_episode() result."""
    (
        eval_episode_score,
        eval_episode_steps,
        cleared_board,
        pellets_start,
        pellets_end,
        purgatory_pellets,
        ghost_proximities,
    ) = result
    return dict(
        eval_episode_score=eval_episode_score,
        eval_episode_steps=eval_episode_steps,
        cleared_board=int(cleared_board),
        eval_pellets_start=pellets_start,
        eval_pellets_end=pellets_end,
        purgatory_pellets=purgatory_pellets,
        ghost_proximities=ghost_proximities,
    )


def candidate_metrics(results: dict[int, list[tuple]]) -> dict:
    """
    Metrics to log for a candidate checkpoint's games, {ticks_per_step: [results]}. The mean
    score weights every speed equally.
    """
    games = [r for speed_results in results.values() for r in speed_results]
    speed_means = [statistics.fmean(r[0] for r in rs) for rs in results.values()]
    metrics = dict(
        candidate_mean_score=statistics.fmean(speed_means),
        candidate_min_speed_score=min(speed_means),
        candidate_min_score=min(r[0] for r in games),
        candidate_cleared_rate=statistics.fmean(int(r[2]) for r in games),
        candidate_pellets_end=statistics.fmean(r[4] for r in games),
    )
    if NORMAL_SPEED in results:
        metrics["candidate_normal_speed_score"] = speed_means[list(results).index(NORMAL_SPEED)]
    return metrics


def learning_rate(iter_num: int) -> float:
    """
    The configured learning rate, decayed along a cosine to lr_final_fraction of it by the
    end of training (1.0, the default: constant).
    """
    progress = min(1.0, iter_num / max(1, wandb.config.num_iters - 1))
    final = wandb.config.lr_final_fraction
    return wandb.config.learning_rate * (final + (1 - final) * 0.5 * (1 + math.cos(math.pi * progress)))


def near_ghost_epsilon() -> "tuple[float, int] | None":
    """(exploration rate, radius) near dangerous ghosts, or None to explore the same everywhere."""
    if wandb.config.epsilon_near_ghost < 0:
        return None
    return (wandb.config.epsilon_near_ghost, wandb.config.near_ghost_radius)


def exploration_epsilon(iter_num: int) -> float:
    """Epsilon falls linearly from initial to final over epsilon_decay_fraction of training, then holds."""
    decay_iters = max(1.0, (wandb.config.num_iters - 1) * wandb.config.epsilon_decay_fraction)
    return lerp(wandb.config.initial_epsilon, wandb.config.final_epsilon, min(1.0, iter_num / decay_iters))


class DeferredMetrics:
    """
    Logs each iteration's metrics one iteration later, so reading the GPU values back doesn't
    make the CPU wait for the GPU every iteration. Also checks the gradient norm then, which
    clip_grad_norm_(error_if_nonfinite=True) would otherwise do with a wait of its own.
    """

    names = ("loss", "grad_norm", "avg_predicted_value", "avg_target_q_value")

    def __init__(self, device: torch.device, reward_scale: float):
        self.device = device
        self.reward_scale = reward_scale
        self.pinned = device.type == "cuda"
        self._pending = None

    def add(self, host_metrics: dict, values: torch.Tensor):
        """Queues this iteration's metrics (values from dqn_update) and logs the previous ones."""
        if self.pinned:
            host = torch.empty(values.shape, dtype=values.dtype, pin_memory=True)
            host.copy_(values, non_blocking=True)
            event = torch.cuda.Event()
            event.record()
        else:
            host, event = values, None
        self.flush()
        self._pending = (host_metrics, host, event)

    def flush(self):
        """Logs the queued metrics, if any (waiting for the GPU to produce them)."""
        if self._pending is None:
            return
        host_metrics, host, event = self._pending
        self._pending = None
        if event is not None:
            event.synchronize()
        values = dict(zip(self.names, host.tolist()))
        if not math.isfinite(values["grad_norm"]):
            raise RuntimeError(
                f"The total norm of gradients is non-finite ({values['grad_norm']}), "
                "so the parameters can't be trusted. Stopping."
            )
        wandb.log({**values, **host_metrics})


def check_replay_storage(replay_buffer) -> None:
    """Stops training if any stored observation didn't decode back exactly (waits for the GPU)."""
    mismatches = replay_buffer.storage.codec.mismatches()
    if mismatches:
        raise RuntimeError(
            f"{mismatches} stored observation values didn't decode back exactly; the "
            "observation format may have changed (see replay_storage.ObsCodec). Stopping."
        )


def cpu_copy(obj):
    """A copy of obj with every tensor cloned to the CPU (for snapshots of live state)."""
    if isinstance(obj, torch.Tensor):
        return obj.detach().to("cpu", copy=True)
    if isinstance(obj, dict):
        return {k: cpu_copy(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(cpu_copy(v) for v in obj)
    return copy.deepcopy(obj)


def _stop_now(signum, frame):
    raise SystemExit(128 + signum)


def train():
    actors = args.num_actors > 0
    evaluator = None
    replay_buffer = None
    # Until training starts (e.g. while the replay memory fills), a stop exits right away, through
    # the `finally` below, so the worker processes are shut down too; _train then saves first.
    prev_sigterm = signal.signal(signal.SIGTERM, _stop_now)
    try:
        if args.eval_workers > 0:
            evaluator = parallel_training.BackgroundEvaluator(
                args.eval_workers, wandb.config.model, ENV_VERSION
            )
        # use epsilon recovered from checkpoint if finetuning,
        # otherwise use configured initial epsilon
        # Split-reward networks (models.HRANetV2) learn a value for each of the game's reward parts
        reward_parts = getattr(model_class, "REWARD_PARTS", 1)
        fill_epsilon = resume_epsilon if resume_epsilon is not None else (wandb.config.initial_epsilon if args.finetune else 1.0)
        # Initialize the replay buffer.
        if actors:
            replay_buffer = parallel_training.ActorReplayBuffer(
                maxlen=wandb.config.replay_buffer_size,
                q_net=q_net,
                model_name=wandb.config.model,
                epsilon=fill_epsilon,
                num_parallel_envs=wandb.config.num_parallel_envs,
                num_actors=args.num_actors,
                max_steps=wandb.config.experience_steps,
                device=device,
                threads_per_actor=args.actor_threads,
                random_start_proportion=wandb.config.random_start_proportion,
                random_pellet_removal=wandb.config.random_pellet_removal,
                near_ghost_epsilon=near_ghost_epsilon(),
                reward_parts=reward_parts,
            )
        else:
            replay_buffer = ReplayBuffer(
                maxlen=wandb.config.replay_buffer_size,
                policy=EpsilonGreedy(MaxQPolicy(q_net), NUM_ACTIONS, fill_epsilon),
                num_parallel_envs=wandb.config.num_parallel_envs,
                random_start_proportion=wandb.config.random_start_proportion,
                random_pellet_removal=wandb.config.random_pellet_removal,
                near_ghost_epsilon=near_ghost_epsilon(),
                device=device,
                storage=ReplayStorage(
                    wandb.config.replay_buffer_size, wandb.config.num_parallel_envs, device, reward_parts
                ),
                reward_parts=reward_parts > 1,
            )
        if wandb.config.n_step > 1:
            if replay_buffer.storage is None:
                raise SystemExit("--n_step needs the replay storage")
            replay_buffer.storage.set_n_step(wandb.config.n_step, wandb.config.discount_factor)
        if replay_buffer.storage is not None:
            load_replay(replay_buffer.storage)
        _train(replay_buffer, evaluator, actors)
    finally:
        signal.signal(signal.SIGTERM, prev_sigterm)
        for resource in (replay_buffer, evaluator):
            if hasattr(resource, "close"):
                resource.close()


def _train(replay_buffer, evaluator, actors: bool):
    replay_buffer.fill()
    replay_buffer.policy.epsilon = float(resume_epsilon) if resume_epsilon is not None else wandb.config.initial_epsilon

    # Initialize the optimizer. Replaying the update as a CUDA graph needs Adam's capturable
    # form; checkpoints load either way.
    graphed = device.type == "cuda" and not args.no_cuda_graph
    optimizer = torch.optim.Adam(q_net.parameters(), lr=wandb.config.learning_rate, capturable=graphed)
    if resume_optimizer_state is not None:
        optimizer.load_state_dict(resume_optimizer_state)
        set_capturable(optimizer, graphed)
        print("Restored optimizer state from checkpoint")
    decay_lr = wandb.config.lr_final_fraction != 1.0
    if decay_lr:
        # A captured update reads a float learning rate once, so give it a tensor to follow
        for group in optimizer.param_groups:
            group["lr"] = torch.tensor(learning_rate(resume_iter), device=device) if graphed else learning_rate(resume_iter)
        print(f"Learning rate: cosine from {wandb.config.learning_rate:g} to "
              f"{wandb.config.learning_rate * wandb.config.lr_final_fraction:g}, "
              f"now {learning_rate(resume_iter):g}")

    best_eval_score = resume_best_eval_score

    def build_metadata(iter_num: int) -> dict:
        metadata = {
            "state_dict": q_net.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "iter_num": iter_num,
            "epsilon": replay_buffer.policy.epsilon,
            "best_eval_score": best_eval_score,
            "best_eval_kind": best_eval_kind(),
            "config": dict(wandb.config) if hasattr(wandb, "config") else {},
            "env_version": ENV_VERSION,
            "single_model": single_model(),
            "ghost_next_obs": ghost_next_obs(),
            "full_game": full_game(),
        }
        try:
            if wandb.run is not None and getattr(wandb.run, "id", None):
                metadata["wandb_run_id"] = wandb.run.id
        except Exception:
            pass
        return metadata

    prev_sigint = signal.signal(signal.SIGINT, _request_exit)
    prev_sigterm = signal.signal(signal.SIGTERM, _request_exit)

    target_q_net = copy.deepcopy(q_net)
    if resume_target_state is not None:
        target_q_net.load_state_dict(resume_target_state)
        print("Restored the target network from checkpoint")
    target_q_net.eval()
    q_net.train()
    if device.type == "cuda" and getattr(type(q_net), "FAST_CUDA", False) and not args.no_compile:
        # Fuses the many small elementwise steps (layer norms, activations, concatenations):
        # ~30-50% less GPU time per update for the graph models. Compiles during the CUDA
        # graph's warm-up updates (~1 min); parameter names and checkpoints are unchanged.
        q_net.compile()
        target_q_net.compile()
        print("torch.compile: on")
    update = (GraphedUpdate if graphed else EagerUpdate)(
        q_net, target_q_net, optimizer, replay_buffer.storage, wandb.config.batch_size,
        reward_scale=wandb.config.reward_scale,
        # n-step targets bootstrap from n steps later (see ReplayStorage.set_n_step)
        discount_factor=wandb.config.discount_factor ** wandb.config.n_step,
        grad_clip_norm=wandb.config.grad_clip_norm,
        huber_delta=wandb.config.huber_delta,
        bf16=args.bf16,
    )
    print(f"Updates: {'CUDA graph' if graphed else 'eager'}")

    deferred_metrics = DeferredMetrics(device, wandb.config.reward_scale)

    def is_candidate_iter(iter_num: int) -> bool:
        return iter_num > 0 and (
            iter_num % wandb.config.best_eval_steps == 0 or iter_num == wandb.config.num_iters - 1
        )

    def consider_candidate(iter_num: int, results: dict[int, tuple], snapshot: dict, metrics: dict) -> None:
        nonlocal best_eval_score
        summary = candidate_metrics(results)
        metrics.update(summary, candidate_iter=iter_num)
        if summary["candidate_mean_score"] > best_eval_score:
            best_eval_score = summary["candidate_mean_score"]
            snapshot["best_eval_score"] = best_eval_score
            checkpoint_dir = Path(args.checkpoint_dir)
            checkpoint_dir.mkdir(exist_ok=True)
            atomic_torch_save(snapshot, checkpoint_dir / "q_net-best.ckpt.pt")
            print(f"New best checkpoint: iter {iter_num}, mean score {best_eval_score:.0f} "
                  f"over {len(results)} speeds x {len(next(iter(results.values())))} games")
        metrics["best_eval_mean_score"] = best_eval_score
    for iter_num in tqdm(range(resume_iter, wandb.config.num_iters), smoothing=0.01):
        if _exit_requested:
            deferred_metrics.flush()
            checkpoint_dir = Path(args.checkpoint_dir)
            checkpoint_dir.mkdir(exist_ok=True)
            if replay_buffer.storage is not None:
                save_replay(replay_buffer.storage, iter_num)
            metadata = build_metadata(iter_num)
            metadata["target_state_dict"] = target_q_net.state_dict()
            # The checkpoint last, so a resume never finds it without its replay memory
            metadata_path = checkpoint_dir / "q_net-latest.ckpt.pt"
            atomic_torch_save(metadata, metadata_path)
            shutil.copyfile(metadata_path, checkpoint_dir / f"q_net-iter{iter_num:07}.ckpt.pt")
            print(f"Checkpoint saved at iter {iter_num}.")
            break
        if iter_num % wandb.config.target_network_update_steps == 0:
            with time_block("Update target network"):
                # Update the target network (in place: a CUDA graph keeps using its tensors)
                target_q_net.load_state_dict(q_net.state_dict())

        if actors:
            # The actors play this iteration's experience while this process updates the
            # network, with the weights from before the update.
            replay_buffer.start_collection(
                wandb.config.experience_steps,
                exploration_epsilon(iter_num),
            )

        if decay_lr:
            set_learning_rate(optimizer, learning_rate(iter_num))
        with time_block("Update the network"):
            # Sample a batch (indices drawn on the device; see replay_storage) and update the
            # network on it (see dqn_update)
            update_metrics = update.run(replay_buffer.storage.sample_indices(wandb.config.batch_size))

        with torch.no_grad():
            # Log metrics. The GPU values are logged by DeferredMetrics a step later.
            metrics = {
                "exploration_epsilon": replay_buffer.policy.epsilon,
            }
            if decay_lr:
                metrics["learning_rate"] = learning_rate(iter_num)
            if iter_num % wandb.config.evaluate_steps == 0:
                # One game, for the learning curve
                if evaluator is None:
                    with time_block("Evaluate the current agent"):
                        metrics.update(eval_metrics(evaluate_episode()))
                else:
                    # Played in the background; if every worker is busy, skipped
                    evaluator.submit(iter_num, q_net, lambda: None)
            if is_candidate_iter(iter_num):
                # candidate_games_per_speed games at each training speed (games differ, so one
                # is mostly luck); the best mean score is kept as q_net-best
                games = wandb.config.candidate_games_per_speed
                if evaluator is None:
                    with time_block("Evaluate a candidate"):
                        results = {
                            k: [parallel_training.evaluate_episode(q_net, device, ENV_VERSION, ticks_per_step=k)
                                for _ in range(games)]
                            for k in training_speeds()
                        }
                    consider_candidate(iter_num, results, build_metadata(iter_num), metrics)
                else:
                    evaluator.submit_candidate(
                        iter_num, q_net, training_speeds(), cpu_copy(build_metadata(iter_num)),
                        games_per_speed=games,
                    )
            if evaluator is not None:
                for eval_iter, result, _ in evaluator.poll():
                    metrics.update(eval_metrics(result), eval_iter=eval_iter)
                for candidate_iter, results, snapshot in evaluator.poll_candidates():
                    consider_candidate(candidate_iter, results, snapshot, metrics)
                metrics["skipped_evals"] = evaluator.skipped
            deferred_metrics.add(metrics, update_metrics)

        if iter_num % 500 == 0:
            # Check this update, and that stored observations decode exactly, before saving
            deferred_metrics.flush()
            check_replay_storage(replay_buffer)
            with time_block("Save checkpoint"):
                # Save a checkpoint.
                checkpoint_dir = Path(args.checkpoint_dir)
                checkpoint_dir.mkdir(exist_ok=True)
                pt_path = checkpoint_dir / "q_net-latest.eval.pt"
                if args.save_legacy_checkpoint:
                    atomic_torch_save(q_net, pt_path)
                    shutil.copyfile(pt_path, checkpoint_dir / f"q_net-iter{iter_num:07}.pt")

                # saves a metadata checkpoint containing the state_dict and
                # metadata like wandb run id and iteration number in order to resume wandb runs
                metadata_path = checkpoint_dir / "q_net-latest.ckpt.pt"
                iter_ckpt_path = checkpoint_dir / f"q_net-iter{iter_num:07}.ckpt.pt"
                atomic_torch_save(build_metadata(iter_num), metadata_path)
                shutil.copyfile(metadata_path, iter_ckpt_path)

                if iter_num % 1_000 == 0:
                    try:
                        wandb.log_artifact(str(iter_ckpt_path), name=f"q_net-iter{iter_num:07}", type="model")
                    except Exception:
                        # Non-fatal: logging artifacts may fail if wandb is disabled.
                        pass

        # Anneal the exploration policy's epsilon.
        replay_buffer.policy.epsilon = exploration_epsilon(iter_num)

        # Collect experience.
        with time_block("Collect experience"):
            if actors:
                replay_buffer.finish_collection()
            else:
                for _ in range(wandb.config.experience_steps):
                    replay_buffer.generate_experience_step()

    deferred_metrics.flush()
    if evaluator is not None and not _exit_requested:
        # Finish the candidates still being played (the last checkpoint's, at least)
        while evaluator.candidates_pending():
            metrics = {}
            for candidate_iter, results, snapshot in evaluator.poll_candidates(timeout=1.0):
                consider_candidate(candidate_iter, results, snapshot, metrics)
            if metrics:
                wandb.log(metrics)
    if not _exit_requested:
        # Finished: a replay memory saved by an earlier stop is out of date
        replay_path().unlink(missing_ok=True)
    signal.signal(signal.SIGINT, prev_sigint)
    signal.signal(signal.SIGTERM, prev_sigterm)


@torch.no_grad()
def visualize_agent(ticks_per_second: float):
    gym = make_gym(DETERMINISTIC_START_CONFIGURATION, visualize_env_version)

    q_net.eval()
    policy = MaxQPolicy(q_net)
    seconds_per_move = gym.ticks_per_step / ticks_per_second

    terminal = sys.stdout.isatty() and os.environ.get("TERM") != "dumb"
    try:
        if terminal:
            print("\033[?25l\033[2J", end="", flush=True)
        reward = 0
        done = False
        for step_num in itertools.count():
            frame_started = time.monotonic()
            heading = f"Step {step_num} | Reward: {reward}"
            if terminal:
                heading = f"\033[H{heading}\033[K"
            print(heading, flush=True)
            gym.print_game_state()
            if terminal:
                print("\033[J", end="", flush=True)
            else:
                print()

            if done:
                break
            reward, done = step_env_once(gym, policy, device)
            time.sleep(max(0.0, seconds_per_move - (time.monotonic() - frame_started)))
    finally:
        if terminal:
            print("\033[?25h", end="", flush=True)


if __name__ == "__main__":
    # Visualize under the rules the shown model was trained with.
    visualize_env_version = ENV_VERSION
    if args.eval:
        # handle loading from both legacy checkpoints and metadata checkpoints
    
        model_class = getattr(models, wandb.config.model)
        q_net = model_class(OBS_SHAPE, NUM_ACTIONS).to(device)
        print(f"q_net has {sum(p.numel() for p in q_net.parameters())} parameters")
    
        ckpt_path = Path(args.eval)
        if ckpt_path.exists():
            loaded = torch.load(ckpt_path, map_location=device, weights_only=False)
            visualize_env_version = checkpoint_env_version(loaded)
            set_single_model(checkpoint_single_model(loaded))
            set_ghost_next_obs(checkpoint_ghost_next_obs(loaded))
            set_full_game(checkpoint_full_game(loaded))
            print(f"Using environment version {visualize_env_version}")
            if isinstance(loaded, dict) and "state_dict" in loaded:
                q_net.load_state_dict(loaded["state_dict"])
            else:
                q_net = loaded
        else:
            raise FileNotFoundError(f"--eval checkpoint not found: {args.eval}")
    else:
        try:
            train()
        except KeyboardInterrupt:
            pass
        wandb.finish()
        if _exit_requested:
            # Not finished: the queue scripts and the launcher only mark a run done on exit 0
            raise SystemExit(128 + _exit_signal)

    # The episode viewer waits for Enter, so only at a terminal (not under the launcher or nohup)
    if not args.no_eval and sys.stdin.isatty():
        while True:
            try:
                visualize_agent(args.playback_tick_rate)
                input("Press enter to view another episode")
            except (KeyboardInterrupt, EOFError):  # Ctrl-C or Ctrl-D ends it
                print()
                break
