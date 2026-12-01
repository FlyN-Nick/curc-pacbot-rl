"""
Fixed-seed evaluation with search: seeds 1..N (or A-B) at each speed, as game_report, all games
at once (speeds 4-14, or up to PACBOT_MAX_SPEED). AlphaZero checkpoints play with their network; DQN checkpoints (any other model) play
with the same search, their Q values as the evaluator (alphazero.QNetworkEvaluator, policy
temperature TEMP, default 0.1).
Usage: eval_az_seeds.py SEEDS OUT.csv CKPT:SIMS[:TEMP] ...
With PACBOT_FULL_GAME=1, every checkpoint plays full games (three lives, board after board, as in
competition) instead of ending at the first lost life or cleared board; "cleared" is then at
least one board, and the boards and lives columns say how many boards it cleared and lives it kept.
Each game's row is written as soon as that game ends (so rows come in the order games finish), and
a progress line is printed every 48 games; the games play exactly as when the rows came at the end.
The moves are logged to OUT.csv.K.moves (K: the checkpoint's place in the list). Run the same
command again after it is stopped and it resumes: it replays the logged moves (seconds, no search),
rewrites the finished games' rows and plays on, with the results of a run that was never stopped.
Delete the .moves files to score from scratch.
Stalls: each row says whether the game stalled (1,000 moves without its score, lives or board
changing), its longest such stretch and where its first stall began. A game also ends once it has
gone PACBOT_STALL_END moves (default 2,000) without one changing, as a stalled robot scores
nothing more in a match; PACBOT_STALL_END=0 plays every game to its end.
When PACBOT_CPU_TAIL games (default 16) or fewer are left, the search runs on the CPU, which is
faster than a busy GPU for so few; PACBOT_CPU_TAIL=0 keeps it on the GPU.
PACBOT_LEAF_BATCH (default 1, the exact sequential search) runs that many simulations of a game
per network call (GumbelConfig.leaf_batch), as a bot playing one game can to use its CPU better.
"""
import csv, hashlib, os, sys, time
import numpy as np, torch
import models, utils
from alphazero import QNetworkEvaluator, evaluate_games, search_config
from pacbot_rs import GumbelConfig
utils.set_single_model(True)
obs_config = utils.replay_buffer_obs_config()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.backends.cudnn.benchmark = True
stall_end = int(os.environ.get("PACBOT_STALL_END", "2000")) or None
cpu_tail = int(os.environ.get("PACBOT_CPU_TAIL", "16"))
leaf_batch = int(os.environ.get("PACBOT_LEAF_BATCH", "1"))
lo, _, hi = sys.argv[1].partition("-")
seeds = range(int(lo), int(hi) + 1) if hi else range(1, int(lo) + 1)
with open(sys.argv[2], "w", newline="") as f:
    out = csv.writer(f)
    out.writerow(["checkpoint", "sims", "temperature", "speed", "seed", "score", "steps", "cleared", "pellets_left",
                  "boards", "lives", "stalled", "longest_quiet", "stall_start", "stall_ended"])
    if utils.full_game():
        print("Full games: three lives, board after board", flush=True)
    for k, spec in enumerate(sys.argv[3:]):
        path, sims, *temp = spec.split(":")
        ck = torch.load(path, map_location=device, weights_only=False)
        cfg = ck["config"]
        net = getattr(models, cfg["model"])(utils.OBS_SHAPE, utils.NUM_ACTIONS).to(device)
        net.load_state_dict(ck["state_dict"]); net = net.to(memory_format=torch.channels_last).eval()
        alphazero = models.is_policy_value(net)  # AlphaZero or PPO; otherwise a DQN
        temperature = float(temp[0]) if temp else 0.1
        if alphazero:
            search = search_config(cfg, int(sims), explore=False, leaf_batch=leaf_batch)  # Gumbel or PUCT, as the run trained
            evaluator, temperature = None, ""
        else:  # DQN: its own reward scale and discount, AlphaZero's search settings
            search = GumbelConfig(num_simulations=int(sims), discount=cfg["discount_factor"],
                                  reward_scale=cfg["reward_scale"], gumbel_scale=0.0, leaf_batch=leaf_batch)
            evaluator = QNetworkEvaluator(net, device, temperature)
        t = time.perf_counter()
        name = path.split("/checkpoints/")[-1]
        total = len(utils.training_speeds()) * len(seeds)
        finished = []

        def write(r, name=name, sims=sims, temperature=temperature, t=t):
            out.writerow([name, sims, temperature, r["speed"], r["seed"], r["score"], r["steps"], int(r["cleared"]), r["pellets_left"],
                          r["boards"], r["lives"], int(r["stalled"]), r["longest_quiet"],
                          "" if r["stall_start"] is None else r["stall_start"], int(r["stall_ended"])])
            f.flush()
            finished.append(r)
            if len(finished) % 48 == 0 or len(finished) == total:
                print(f"  {name} sims {sims}: {len(finished)} of {total} games done, "
                      f"{time.perf_counter()-t:.0f}s", flush=True)

        with open(path, "rb") as ckf:
            key = hashlib.sha256(ckf.read()).hexdigest()
        move_log = f"{sys.argv[2]}.{k}.moves"
        if os.path.exists(move_log):
            with open(move_log) as lf:
                print(f"  {name} sims {sims}: found {move_log} ({sum(1 for _ in lf) - 1} moves), resuming from it if it is this evaluation's", flush=True)
        res = evaluate_games(net, device, utils.ENV_VERSION, obs_config, utils.training_speeds(), seeds, search=search,
                             evaluator=evaluator, on_done=write, move_log=move_log, log_key=key,
                             stall_end=stall_end, cpu_tail=cpu_tail)
        sc = np.array([r["score"] for r in res])
        by = lambda lo, hi: np.mean([r["score"] for r in res if lo <= r["speed"] <= hi])
        slow = f" 15-18 {by(15, 18):.0f}" if utils.max_speed() > 14 else ""
        boards = f" | boards {np.mean([r['boards'] for r in res]):.2f}" if utils.full_game() else ""
        print(f"{name} sims {sims}{f' temp {temperature}' if temperature != '' else ''}: mean {sc.mean():.0f} (se {sc.std()/np.sqrt(len(sc)):.0f}) | 4-8 {by(4,8):.0f} 9-11 {by(9,11):.0f} "
              f"12-14 {by(12,14):.0f}{slow} | cleared {np.mean([r['cleared'] for r in res]):.0%}{boards} | "
              f"stalled {np.mean([r['stalled'] for r in res]):.1%} | {time.perf_counter()-t:.0f}s", flush=True)
