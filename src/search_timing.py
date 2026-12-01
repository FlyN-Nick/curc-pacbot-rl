"""
How many search simulations a network can afford per move on this machine (meant for the
competition laptop, an M2 Max MacBook Pro), the way the bot searches: one game, one search per
move, with an idle gap between moves as in a real game. On the CPU by default (as the bot
searches on a Mac); --device mps times Apple's GPU instead, and --keep-warm keeps that GPU busy
with throwaway work during the gaps, since it slows down when idle between moves.

For each network it plays real moves at a few fixed simulation counts, times every search, fits
time per move = fixed + per_sim * simulations, and prints how many simulations fit in the bot's
budget (by default half of a move's time, like --search auto) at each speed (ticks per move; a
move takes speed/24 s). --leaf-batch N runs N simulations per network call (GumbelConfig.leaf_batch).

Run from src/, e.g.
  uv run python search_timing.py CKPT1 CKPT2 untrained:MazeGraphPVNetWide --leaf-batch 4 --out timing.json
"""

import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time

import numpy as np
import torch

import models
import utils
from alphazero import NetworkEvaluator, search_config
from pacbot_rs import gumbel_search

DEFAULT_CFG = {"discount": 0.99, "reward_scale": 0.02, "c_visit": 50.0, "c_scale": 0.1}


def load(spec: str):
    """A checkpoint path, or untrained:ModelName (timing doesn't depend on the weights)."""
    if spec.startswith("untrained:"):
        name = spec.split(":", 1)[1]
        return name, getattr(models, name)(utils.OBS_SHAPE, utils.NUM_ACTIONS), dict(DEFAULT_CFG, model=name)
    ck = torch.load(spec, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    net = getattr(models, cfg["model"])(utils.OBS_SHAPE, utils.NUM_ACTIONS)
    net.load_state_dict(ck["state_dict"])
    return cfg["model"], net, cfg


def sync(device):
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def idle(gap, net, device, keep_warm):
    """The gap between moves: sleep, or (keep_warm) keep the GPU running throwaway forwards."""
    if not keep_warm:
        time.sleep(gap)
        return
    dummy = torch.zeros((1, *utils.OBS_SHAPE), device=device)
    end = time.perf_counter() + gap
    while time.perf_counter() < end:
        net(dummy)
        sync(device)


def time_net(spec, sims_list, moves, gap, seed, device=torch.device("cpu"), keep_warm=False, leaf_batch=1):
    model, net, cfg = load(spec)
    net = net.to(device).to(memory_format=torch.channels_last).eval()
    params = sum(p.numel() for p in net.parameters())
    evaluator = NetworkEvaluator(net, device)
    obs_config = utils.replay_buffer_obs_config()
    rows = []
    with torch.inference_mode():
        for sims in sims_list:
            search = search_config(cfg, sims, explore=False, leaf_batch=leaf_batch)
            env = utils.make_gym(utils.speed_configuration(8), utils.ENV_VERSION, seed=seed)
            for w in range(3):  # warm-up, not timed
                gumbel_search([env], evaluator, search, obs_config, w)
            times, calls = [], []
            for m in range(moves):
                idle(gap, net, device, keep_warm)  # between moves; the chip may clock down meanwhile
                c0 = evaluator.calls
                t = time.perf_counter()
                action = int(gumbel_search([env], evaluator, search, obs_config, m)[0][0])
                times.append(time.perf_counter() - t)
                calls.append(evaluator.calls - c0)
                _, done = env.step(action)
                if done:
                    env = utils.make_gym(utils.speed_configuration(8), utils.ENV_VERSION, seed=seed + m + 1)
            med = statistics.median(times)
            p90 = float(np.percentile(times, 90))
            rows.append({"sims": sims, "median_ms": med * 1e3, "p90_ms": p90 * 1e3,
                         "calls_per_move": float(np.mean(calls)), "times_ms": [x * 1e3 for x in times], "calls": calls})
            print(f"  {spec}  sims {sims:4d}: median {med * 1e3:7.1f} ms/move  p90 {p90 * 1e3:7.1f}  "
                  f"{np.mean(calls):5.1f} network calls/move ({1e3 * sum(times) / max(1, sum(calls)):.2f} ms/call)", flush=True)
    # Time per move = fixed + per_sim * simulations, over every timed move. (Batched, a call
    # evaluates up to leaf_batch states, so it is fitted per simulation, not per call. An
    # untrained network's paths end in lost lives more often, which needs no evaluation, so its
    # per-simulation cost comes out a little low.)
    x = np.concatenate([[r["sims"]] * len(r["times_ms"]) for r in rows]).astype(float)
    y = np.concatenate([r["times_ms"] for r in rows])
    per_call, fixed = np.polyfit(x, y, 1)
    # A cautious fit: the same slope, the fixed part raised to cover 90% of moves
    fixed90 = float(np.percentile(y - per_call * x, 90))
    return {"spec": spec, "model": model, "params": params, "device": device.type, "keep_warm": keep_warm,
            "leaf_batch": leaf_batch, "rows": rows,
            "fit_median": {"fixed_ms": float(fixed), "per_sim_ms": float(per_call)},
            "fit_p90": {"fixed_ms": fixed90, "per_sim_ms": float(per_call)}}


def affordable(fit, budget_ms, cap):
    n = (budget_ms - fit["fixed_ms"]) / max(fit["per_sim_ms"], 1e-9)
    return int(max(0, min(cap, n)))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("nets", nargs="+", help="checkpoint paths, or untrained:ModelName")
    p.add_argument("--sims", default="16,32,64,128,256", help="simulation counts to time")
    p.add_argument("--moves", type=int, default=40, help="timed moves per simulation count")
    p.add_argument("--gap", type=float, default=0.2, help="idle seconds between moves")
    p.add_argument("--budget", type=float, default=0.5, help="share of a move's time for the search (bot default 0.5)")
    p.add_argument("--max-sims", type=int, default=512)
    p.add_argument("--threads", type=int, default=0, help="torch CPU threads (0: torch's default, as the bot)")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--out", default="search_timing.json")
    p.add_argument("--device", default="cpu", choices=["cpu", "mps", "cuda"],
                   help="where the network runs (the search itself is always on the CPU)")
    p.add_argument("--keep-warm", action="store_true",
                   help="on a GPU, run throwaway forwards between moves instead of sleeping")
    p.add_argument("--leaf-batch", type=int, default=1, help="simulations per network call (1: the sequential search)")
    p.add_argument("--child", help=argparse.SUPPRESS)  # internal: time one network, write its result here
    a = p.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    utils.set_single_model(True)
    sims_list = [int(x) for x in a.sims.split(",")]
    if len(set(sims_list)) < 2:
        p.error("--sims needs at least two simulation counts (the fit needs them)")
    device = torch.device(a.device)
    if a.device == "mps" and not torch.backends.mps.is_available():
        p.error("--device mps: Metal isn't available in this PyTorch")
    if a.keep_warm and a.device == "cpu":
        p.error("--keep-warm is for a GPU (--device mps)")
    if a.child:
        json.dump(time_net(a.nets[0], sims_list, a.moves, a.gap, a.seed, device, a.keep_warm, a.leaf_batch),
                  open(a.child, "w"))
        return
    speeds = list(range(4, 15)) + [18]
    info = {"machine": platform.platform(), "processor": platform.processor(), "torch": torch.__version__,
            "torch_threads": torch.get_num_threads(), "gap_s": a.gap, "budget": a.budget,
            "device": a.device, "keep_warm": a.keep_warm, "leaf_batch": a.leaf_batch}
    print(f"{info['machine']} | torch {info['torch']} | {info['torch_threads']} threads | {a.device}"
          f"{' (kept warm)' if a.keep_warm else ''} | leaf batch {a.leaf_batch} | gap {a.gap}s | budget {a.budget}")
    # Each network in a fresh process, as the bot runs one network, so none inherits another's
    # warmed-up or cluttered state. Timings swing with whatever else runs: on a busy machine the
    # same network measured 1.5 to 3.4 ms a call, so close other apps and run it twice.
    results = []
    for spec in a.nets:
        print(f"{spec}:", flush=True)
        with tempfile.NamedTemporaryFile(suffix=".json") as tmp:
            argv = [sys.executable, "-W", "ignore", os.path.abspath(__file__), spec, "--child", tmp.name,
                    "--sims", a.sims, "--moves", str(a.moves), "--gap", str(a.gap), "--seed", str(a.seed)]
            if a.threads:
                argv += ["--threads", str(a.threads)]
            argv += ["--device", a.device, "--leaf-batch", str(a.leaf_batch)] + (["--keep-warm"] if a.keep_warm else [])
            subprocess.run(argv, check=True)
            results.append(json.load(open(tmp.name)))
    print("\nSimulations that fit in the budget (median fit / p90 fit), by speed (ticks per move):")
    print(f"{'network':38s}{'ms/sim':>8s}" + "".join(f"{s:>9d}" for s in speeds))
    for r in results:
        cells = []
        for s in speeds:
            budget_ms = a.budget * s / 24 * 1000
            cells.append(f"{affordable(r['fit_median'], budget_ms, a.max_sims)}/{affordable(r['fit_p90'], budget_ms, a.max_sims)}")
        print(f"{r['spec'][-38:]:38s}{r['fit_median']['per_sim_ms']:8.2f}" + "".join(f"{c:>9s}" for c in cells))
        r["affordable"] = {s: {"median": affordable(r["fit_median"], a.budget * s / 24 * 1000, a.max_sims),
                               "p90": affordable(r["fit_p90"], a.budget * s / 24 * 1000, a.max_sims)} for s in speeds}
    json.dump({"info": info, "results": results}, open(a.out, "w"), indent=1)
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
