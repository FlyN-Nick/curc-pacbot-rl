"""
Pieces of AlphaZero-style training (algorithms/train_alphazero.py) with Gumbel search
(pacbot_rs.gumbel_search; see pacbot_rs/src/gumbel.rs):

- NetworkEvaluator: the policy and value network, as the callable the search evaluates
  batches of leaves with.
- Targets: each game's moves, turned into training examples once their value target is known:
  the td_steps-step return (rewards in the network's units, discounted) bootstrapped from the
  search's value td_steps moves later, or the rewards up to the end of the game.
- TrainingStore: the newest training examples (observation, improved policy, legal moves,
  value target) on the training device, observations stored as bits like replay_storage.
- evaluate_games: fixed-seed games at each speed, played by the network alone (greedy policy)
  or with search, several games at once.
- search_config: the search a run trains or plays with, from its settings: Gumbel's rules (the
  default) or classic AlphaZero / MuZero PUCT ("search": "puct").
"""

from __future__ import annotations

import contextlib
import copy
import json
import os
from collections import deque
from typing import NamedTuple

import numpy as np
import torch
import torch.nn.functional as F

from pacbot_rs import GumbelConfig, PacmanGym, gumbel_search
from replay_storage import ObsCodec
from utils import NUM_ACTIONS, check_delay, latency_obs, obs_shape, full_game, latency_max, make_gym, speed_configuration, stall_delay


# Search settings added after the first runs, with the values those runs used (Gumbel search)
SEARCH_DEFAULTS = {
    "search": "gumbel",  # or "puct": classic AlphaZero / MuZero search (pacbot_rs/src/gumbel.rs)
    "c_puct": 1.25,  # PUCT's exploration constant and its growth with visits (MuZero's c1, c2)
    "c_puct_base": 19652.0,
    "dirichlet_alpha": 10.0,  # root noise concentration, divided among the legal moves
    "dirichlet_fraction": 0.25,  # share of the root prior that is noise, in training
    "puct_temperature": "muzero",  # training moves ~ visits^(1/T); "muzero": 1, 0.5, 0.25 by progress
}
SEARCH_RULES = ("gumbel", "puct")


def puct_temperature(setting, progress: float) -> float:
    """
    The temperature of PUCT's training moves: a number, or "muzero" for MuZero's schedule
    (1 for the first half of training, 0.5 for the next quarter, 0.25 after).
    """
    if setting == "muzero":
        return 1.0 if progress < 0.5 else 0.5 if progress < 0.75 else 0.25
    return float(setting)


def search_config(cfg, num_simulations: int, explore: bool, threads: int = 1, progress: float = 0.0,
                  leaf_batch: int = 1) -> GumbelConfig:
    """
    The search an AlphaZero run trains with (explore: Gumbel or Dirichlet noise and, for PUCT,
    sampled moves) or plays with (no exploration), from its settings (a checkpoint's config or
    wandb.config). Runs from before the PUCT option get Gumbel search, as they trained with.
    """
    def get(key):
        try:
            value = cfg[key]
        except KeyError:
            return SEARCH_DEFAULTS[key]
        return SEARCH_DEFAULTS[key] if value is None else value

    rule = get("search")
    if rule not in SEARCH_RULES:
        raise ValueError(f"search must be one of {SEARCH_RULES}, got {rule!r}")
    return GumbelConfig(num_simulations=num_simulations, discount=cfg["discount"], reward_scale=cfg["reward_scale"],
                        c_visit=cfg["c_visit"], c_scale=cfg["c_scale"], gumbel_scale=1.0 if explore else 0.0,
                        threads=threads, puct=rule == "puct", c_puct=float(get("c_puct")),
                        c_puct_base=float(get("c_puct_base")), dirichlet_alpha=float(get("dirichlet_alpha")),
                        dirichlet_fraction=float(get("dirichlet_fraction")),
                        temperature=puct_temperature(get("puct_temperature"), progress), leaf_batch=leaf_batch)


class NetworkEvaluator:
    """
    (obs float32 (B, 17, 28, 31), legal bool (B, 5)) -> (values (B,), logits (B, 5)) as NumPy.

    With `max_batch` on CUDA, every call runs one CUDA graph of the network on max_batch
    observations (the rest of the batch padding): a search makes dozens of small calls per move,
    and replaying a graph skips launching each kernel (~2.5 ms per call instead of ~4-6 ms for
    256 states on a busy GPU). The graph reads the network's parameters where they are, so it
    follows the training updates made in place (optimizer steps, load_state_dict); the network
    must not have batch statistics (batch norm) or other state that differs in training mode.
    """

    def __init__(self, net: torch.nn.Module, device: torch.device, max_batch: int | None = None) -> None:
        self.net = net
        self.device = device
        self.calls = 0
        self.states = 0
        self._graph = None
        if max_batch is not None and device.type == "cuda":
            self._capture(max_batch)

    @torch.inference_mode()
    def _capture(self, max_batch: int) -> None:
        self._input = torch.zeros((max_batch, *obs_shape()), device=self.device).contiguous(
            memory_format=torch.channels_last)
        side = torch.cuda.Stream(self.device)
        side.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(side):
            for _ in range(3):  # warm-up (and cuDNN's choice of algorithms) before capturing
                self.net(self._input)
        torch.cuda.current_stream(self.device).wait_stream(side)
        self._graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._graph):
            self._logits, self._value = self.net(self._input)

    @torch.inference_mode()
    def __call__(self, obs: np.ndarray, legal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        self.calls += 1
        n = obs.shape[0]
        self.states += n
        if self._graph is not None and n <= self._input.shape[0]:
            self._input[:n].copy_(torch.from_numpy(obs))
            self._graph.replay()
            logits, value = self._logits[:n], self._value[:n]
        else:
            logits, value = self.net(torch.from_numpy(obs).to(self.device, non_blocking=True))
        return value.float().cpu().numpy(), logits.float().cpu().numpy()


class QNetworkEvaluator:
    """
    A DQN Q network as the search's evaluator, so DQN agents can play with the same search:
    the value of a state is its best legal Q value, and the policy's logits are the legal Q
    values divided by `temperature`. DQN training uses the same reward scale and discount as
    the search (0.02 and 0.99), so its Q values are already in the search's units.
    """

    def __init__(self, q_net: torch.nn.Module, device: torch.device, temperature: float) -> None:
        self.q_net = q_net
        self.device = device
        self.temperature = temperature

    @torch.inference_mode()
    def __call__(self, obs: np.ndarray, legal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        q = self.q_net(torch.from_numpy(obs).to(self.device)).float()
        q = q.masked_fill(~torch.from_numpy(legal).to(self.device), -torch.inf)
        value = q.amax(dim=1)
        logits = (q / self.temperature).masked_fill(q == -torch.inf, 0.0)
        return value.cpu().numpy(), logits.cpu().numpy()


class Example(NamedTuple):
    obs: np.ndarray     # (17, 28, 31) float32
    legal: np.ndarray   # (5,) bool
    policy: np.ndarray  # (5,) float32, the search's improved policy
    value: float        # the value target, in the network's units


class Targets:
    """
    Each game's recent moves, until their td_steps-step value targets are known. add() takes a
    move (the state's observation, legal moves, the search's policy and value, and the scaled
    reward the move got) and returns the examples it completes; end() completes a game's
    remaining moves when it ends (no bootstrap after the end).
    """

    def __init__(self, num_games: int, td_steps: int, discount: float) -> None:
        if td_steps < 1:
            raise ValueError(f"td_steps must be at least 1, got {td_steps}")
        self.td_steps = td_steps
        self.discount = discount
        self._pending: list[deque] = [deque() for _ in range(num_games)]

    def _complete(self, moves: list, bootstrap: float) -> Example:
        """The example for moves[0]: its rewards, then `bootstrap` discounted past them all."""
        ret = bootstrap
        for move in reversed(moves):
            ret = move[4] + self.discount * ret
        obs, legal, policy, _, _ = moves[0]
        return Example(obs, legal, policy, float(ret))

    def add(self, game: int, obs: np.ndarray, legal: np.ndarray, policy: np.ndarray,
            search_value: float, reward: float) -> list[Example]:
        pending = self._pending[game]
        pending.append((obs, legal, policy, search_value, reward))
        done = []
        while len(pending) > self.td_steps:
            # The move td_steps after the oldest has its search value: the oldest is complete
            moves = [pending[i] for i in range(self.td_steps)]
            done.append(self._complete(moves, pending[self.td_steps][3]))
            pending.popleft()
        return done

    def cut(self, game: int) -> list[Example]:
        """Completes a game's remaining moves when it is cut short (not over): each bootstraps
        from the search value of the last move's state, past the rewards up to it; that last move
        has no later value to bootstrap from and is dropped."""
        pending = list(self._pending[game])
        self._pending[game].clear()
        if not pending:
            return []
        last_value = pending[-1][3]
        return [self._complete(pending[i:-1], last_value) for i in range(len(pending) - 1)]

    def end(self, game: int) -> list[Example]:
        pending = list(self._pending[game])
        self._pending[game].clear()
        return [self._complete(pending[i:], 0.0) for i in range(len(pending))]


class Batch(NamedTuple):
    obs: torch.Tensor     # (B, 17, 28, 31) float32
    legal: torch.Tensor   # (B, 5) bool
    policy: torch.Tensor  # (B, 5) float32
    value: torch.Tensor   # (B,) float32


class TrainingStore:
    """The newest `capacity` examples on `device`; sample() draws uniformly with replacement."""

    def __init__(self, capacity: int, device: torch.device) -> None:
        self.capacity = capacity
        self.device = device
        self.codec = ObsCodec(device, latency=latency_obs())
        self._plain_obs = device.type == "mps"
        if self._plain_obs:
            self._obs_stores = (torch.zeros((capacity, *obs_shape()), dtype=torch.float32, device=device),)
        else:
            self._obs_stores = ObsCodec.stores(capacity, device, latency=latency_obs())
        self._legal = torch.zeros((capacity, NUM_ACTIONS), dtype=torch.bool, device=device)
        self._policy = torch.zeros((capacity, NUM_ACTIONS), dtype=torch.float32, device=device)
        self._value = torch.zeros(capacity, dtype=torch.float32, device=device)
        self.total = 0

    def __len__(self) -> int:
        return min(self.total, self.capacity)

    def add(self, examples: list[Example]) -> None:
        if not examples:
            return
        for start in range(0, len(examples), self.capacity):
            self._add(examples[start:start + self.capacity])

    def _add(self, examples: list[Example]) -> None:
        n = len(examples)
        obs = torch.from_numpy(np.stack([e.obs for e in examples])).to(self.device)
        parts = (obs,) if self._plain_obs else self.codec.encode(obs)
        columns = list(zip(self._obs_stores, parts)) + [
            (self._legal, torch.from_numpy(np.stack([e.legal for e in examples])).to(self.device)),
            (self._policy, torch.from_numpy(np.stack([e.policy for e in examples])).to(self.device)),
            (self._value, torch.tensor([e.value for e in examples], dtype=torch.float32, device=self.device)),
        ]
        start = self.total % self.capacity
        first = min(n, self.capacity - start)
        for store, part in columns:
            store[start:start + first] = part[:first]
            if first < n:
                store[:n - first] = part[first:]
        self.total += n

    def sample(self, batch_size: int) -> Batch:
        if len(self) == 0:
            raise ValueError("the store is empty")
        idx = torch.randint(len(self), (batch_size,), device=self.device)
        if self._plain_obs:
            obs = self._obs_stores[0][idx]
        else:
            obs = self.codec.decode(*(store[idx] for store in self._obs_stores))
        return Batch(obs, self._legal[idx], self._policy[idx], self._value[idx])


def losses(net: torch.nn.Module, batch: Batch) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(policy loss: cross entropy with the improved policy over the legal moves, value loss:
    mean squared error, policy entropy)."""
    logits, value = net(batch.obs)
    log_policy = F.log_softmax(logits.masked_fill(~batch.legal, -torch.inf), dim=1).masked_fill(~batch.legal, 0.0)
    policy_loss = -(batch.policy * log_policy).sum(dim=1).mean()
    value_loss = F.mse_loss(value, batch.value)
    entropy = -(log_policy.exp() * log_policy).sum(dim=1).mean()
    return policy_loss, value_loss, entropy


@torch.inference_mode()
def evaluate_games(net: torch.nn.Module, device: torch.device, env_version: int, obs_config,
                   speeds, seeds, search: GumbelConfig | None = None, max_steps: int | None = None,
                   search_seed: int = 0, evaluator=None, on_done=None, move_log: str | None = None,
                   log_key: str = "", stall_end: int | None = None, cpu_tail: int = 0,
                   sims_by_speed: dict | None = None, leaf_batch_rule=None,
                   search_delay: tuple | None = None) -> list[dict]:
    """
    Plays one game per (speed, seed) from the normal start, all at once, until each loses a
    life, clears the board or reaches max_steps (10,000), or with utils.full_game() until it
    loses its last life (or reaches max_steps, 40,000): greedily by the network's policy, or
    with `search` (use gumbel_scale=0 for no exploration). The search evaluates states with
    `evaluator` if given (e.g. QNetworkEvaluator), else with the network. Returns one dict per
    game: speed, seed, score, steps, cleared, pellets_left, boards (boards cleared) and lives
    (lives left). `on_done`, if given, is called with each game's dict as soon as that game ends
    (the games still play exactly as without it).

    `move_log`, if given, is a file the moves are written to as they are played, one line per
    move of the games still playing, after a header naming the evaluation (`log_key`, e.g. a
    checkpoint's hash, with the speeds, seeds, search and game settings). If the file already
    holds a log of the same evaluation (a stopped run's), its moves are replayed without
    searching and play continues from there: the games still playing are then exactly those of
    the stopped run, in the same places in the batch, so each search draws the same random
    numbers and the results are those of a run that was never stopped (given the same
    network outputs). A log of a different evaluation is moved aside to FILE.stale.

    Stalls: a game's quiet stretch is a run of moves in which its score, lives and board don't
    change. Each game's result says whether it stalled (a quiet stretch of at least STALL_FLAG,
    1,000 moves), its longest quiet stretch, and the move its first stall began on. With
    `stall_end`, a game also ends once a quiet stretch reaches that many moves (as a stalled robot
    would score nothing more in a match); by default games play on to the end.

    `cpu_tail`: once that many games or fewer are still playing, the search evaluates on the CPU
    (a copy of the network) instead of the GPU, which is faster for a handful of games on a busy
    GPU. The games play the same way, up to the devices' rounding. 0 (the default) never switches.

    `sims_by_speed` ({speed: simulations}) gives each game's search the simulations for its speed
    instead of search.num_simulations, e.g. what a laptop can run in a move's time at that speed;
    `leaf_batch_rule` (see leaf_batch_for) then sets each one's simulations per network call. The
    games still share each wave's network call. Without them every game searches alike.

    `search_delay` ((latency_max, stall_prob, stall_min, stall_max), see utils.search_delay): the
    delays the search assumes, in place of the game's own. The games themselves keep their delays;
    only the search's copies of them change, e.g. (0, 0.0, 0, 0) for a bot whose search assumes
    the robot moves on time. None (the default): the search assumes the game's, exactly as before.
    """
    full = full_game()
    if max_steps is None:
        max_steps = 40_000 if full else 10_000
    net.eval()
    games = []
    for speed in speeds:
        for seed in seeds:
            env = make_gym(speed_configuration(speed), env_version)
            env.seed = seed
            games.append({"speed": speed, "seed": seed, "env": env, "steps": 0, "done": False,
                          "state": game_progress_key(env), "quiet": 0, "longest_quiet": 0, "stall_start": None,
                          "stall_ended": False})
    if search is not None and evaluator is None:
        batch = search.leaf_batch
        if sims_by_speed is not None:
            batch = max(leaf_batch_for(sims_by_speed[s], leaf_batch_rule, search.leaf_batch) for s in speeds)
        evaluator = NetworkEvaluator(net, device, max_batch=len(games) * batch)
    header = {
        "key": log_key, "env_version": env_version, "speeds": list(speeds), "seeds": list(seeds),
        "search": _search_repr(search), "search_seed": search_seed, "max_steps": max_steps, "full_game": full,
        "latency_max": latency_max(), "evaluator": type(evaluator).__name__,
        "temperature": getattr(evaluator, "temperature", None)}
    if stall_end is not None:  # (only when on, so logs made without it still match)
        header["stall_end"] = stall_end
    prob, s_min, s_max = stall_delay()
    if prob > 0.0 and s_max > 0:  # (only when on, so existing logs stay unchanged)
        header["stall_delay"] = [prob, s_min, s_max]
    if all(g["env"].anger_fix for g in games):  # (logs without it are from before it, or with it off)
        header["anger_fix"] = True
    if search_delay is not None:  # (only when given, so existing logs stay unchanged)
        search_delay = check_delay(search_delay)
        header["search_delay"] = list(search_delay)
    if sims_by_speed is not None:
        header["sims_by_speed"] = {str(s): int(sims_by_speed[s]) for s in speeds}
        header["leaf_batch_rule"] = str(leaf_batch_rule if leaf_batch_rule is not None else search.leaf_batch)
    logged, log = _open_move_log(move_log, header)
    step = 0
    while True:
        live = [g for g in games if not g["done"]]
        if not live:
            break
        envs: list[PacmanGym] = [g["env"] for g in live]
        if search is not None and len(live) <= cpu_tail and step >= len(logged):
            evaluator = _on_cpu(evaluator)
        if step < len(logged):  # replaying a stopped run's moves
            actions = logged[step]
            if len(actions) != len(live):
                raise ValueError(f"{move_log}: move {step} has {len(actions)} moves for {len(live)} games")
        elif search is None:
            obs = np.stack([e.obs_numpy(obs_config) for e in envs])
            legal = torch.tensor([e.action_mask() for e in envs], device=device)
            logits, _ = net(torch.from_numpy(obs).to(device))
            actions = logits.masked_fill(~legal, -torch.inf).argmax(dim=1).tolist()
        else:
            kw = {}
            if sims_by_speed is not None:
                sims = [int(sims_by_speed[g["speed"]]) for g in live]
                kw = {"num_simulations": sims,
                      "leaf_batch": [leaf_batch_for(n, leaf_batch_rule, search.leaf_batch) for n in sims]}
            with _assumed_delay(envs, search_delay):
                actions = gumbel_search(envs, evaluator, search, obs_config, search_seed + step, **kw)[0].tolist()
        if log is not None and step >= len(logged):
            log.write(" ".join(str(int(a)) for a in actions) + "\n")
            log.flush()
        step += 1
        for g, action in zip(live, actions):
            _, done = g["env"].step(int(action))
            g["steps"] += 1
            state = game_progress_key(g["env"])
            if state != g["state"]:
                g["state"], g["quiet"] = state, 0
            else:
                g["quiet"] += 1
                g["longest_quiet"] = max(g["longest_quiet"], g["quiet"])
                if g["quiet"] == STALL_FLAG and g["stall_start"] is None:
                    g["stall_start"] = g["steps"] - STALL_FLAG
                if stall_end is not None and g["quiet"] >= stall_end:
                    g["stall_ended"] = True
            if done or g["steps"] >= max_steps or g["stall_ended"]:
                g["done"] = True
                if on_done is not None:
                    on_done(_game_result(g, full))
    if log is not None:
        log.close()
    return [_game_result(g, full) for g in games]


STALL_FLAG = 1_000  # a quiet stretch this long (moves) is a stall


@contextlib.contextmanager
def _assumed_delay(envs: list, delay: tuple | None):
    """
    Within it, the games carry `delay` (latency_max, stall_prob, stall_min, stall_max), so a search
    of them (which plays copies of them) assumes it; afterwards each game's own is back. The games'
    delay seeds aren't touched, so their coming delays are unchanged. None: nothing changes.
    """
    if delay is None:
        yield
        return
    own = [(e.latency_max, e.stall_prob, e.stall_min, e.stall_max) for e in envs]
    try:
        for e in envs:
            e.latency_max, e.stall_prob, e.stall_min, e.stall_max = delay
        yield
    finally:
        for e, d in zip(envs, own):
            e.latency_max, e.stall_prob, e.stall_min, e.stall_max = d


def leaf_batch_for(sims: int, rule, default: int = 1) -> int:
    """
    Simulations per network call for a search of `sims` simulations: `rule` is a number (that
    many, at most sims), "waves:W" (sims // W, between 1 and 16, so the search keeps at least W
    waves: each wave can deepen the tree by only one node along any path), or None (`default`).
    """
    if rule is None:
        rule = default
    if isinstance(rule, str) and rule.startswith("waves:"):
        waves = int(rule.split(":", 1)[1])
        if waves < 1:
            raise ValueError(f"leaf batch rule {rule!r}: waves must be at least 1")
        return max(1, min(16, sims // waves))
    batch = int(rule)
    if batch < 1:
        raise ValueError(f"leaf batch rule {rule!r}: at least 1")
    return min(batch, sims)


def game_progress_key(env: PacmanGym) -> tuple:
    """What a quiet stretch must leave unchanged: the score, lives and board."""
    return env.score(), env.lives(), env.level()


def _on_cpu(evaluator):
    """The evaluator with a CPU copy of its network (itself if already on the CPU)."""
    device = getattr(evaluator, "device", None)
    if device is None or device.type == "cpu":  # (or an evaluator we can't move, e.g. a test's function)
        return evaluator
    torch.set_num_threads(min(4, os.cpu_count() or 1))  # a few games: a few threads, leave the rest alone
    cpu = torch.device("cpu")
    if isinstance(evaluator, QNetworkEvaluator):
        return QNetworkEvaluator(copy.deepcopy(evaluator.q_net).to(cpu).eval(), cpu, evaluator.temperature)
    return NetworkEvaluator(copy.deepcopy(evaluator.net).to(cpu).eval(), cpu)


def _search_repr(search) -> str:
    """The search settings for a move log's header; without leaf_batch when it's 1 (the default,
    the exact sequential search), so logs from before the setting still match."""
    text = repr(search)
    if search is not None and search.leaf_batch == 1:
        text = text.replace(", leaf_batch: 1 }", " }")
    return text


def _open_move_log(path: str | None, header: dict):
    """evaluate_games' move log: (the moves already logged for this evaluation, the file open
    for appending), keeping only whole lines of a log with this header; (no moves, None) without
    a path."""
    if path is None:
        return [], None
    head = json.dumps(header, sort_keys=True)
    logged = []
    if os.path.exists(path):
        with open(path) as f:
            text = f.read()
        lines = text.split("\n")[:-1]  # whole lines only: a stopped run may have left half of one
        if lines and lines[0] == head:
            logged = [[int(a) for a in line.split()] for line in lines[1:]]
        else:
            os.replace(path, path + ".stale")
    log = open(path, "w")  # rewritten with only whole lines, then appended to
    log.write(head + "\n")
    for actions in logged:
        log.write(" ".join(map(str, actions)) + "\n")
    log.flush()
    return logged, log


def _game_result(g: dict, full: bool) -> dict:
    """evaluate_games' dict for one game (a finished game's env no longer changes)."""
    env = g["env"]
    boards = env.level() - 1
    # A full game's "cleared": at least one board cleared
    cleared = boards > 0 if full else env.is_done() and env.lives() == 3
    return {"speed": g["speed"], "seed": g["seed"], "score": env.score(), "steps": g["steps"],
            "cleared": cleared, "pellets_left": 0 if cleared and not full else env.remaining_pellets(),
            "boards": boards, "lives": env.lives(), "stalled": g["stall_start"] is not None,
            "longest_quiet": g["longest_quiet"], "stall_start": g["stall_start"], "stall_ended": g["stall_ended"]}
