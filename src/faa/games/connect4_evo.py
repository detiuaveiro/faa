"""Fitness of a Connect Four column-scoring network: games against a pool (a random player and the tactician), half as
red and half as yellow. Per game win +1, draw +0.3, loss -1; the fitness is minus the mean (MINIMISED).

The network sees six numbers per column (I win here, I must block here, it hands the opponent a win, centrality, longest
line of mine through it, playable) and scores the seven columns with the same weights.

The curriculum of Class 13 (like `ttt_evo`) is below the plain `Fitness`: sessions `Moves` (puzzles labelled by the
alpha-beta solver of `c4_solver`), `Tournament` (pool with a hall of fame) and `Strong` (alpha-beta depth 4 from every
two-ply opening), and `judge`, the final W/D/L table that is never a fitness. All are module-level, deterministic and
MINIMISED, so that pyBlindOpt can send them to worker processes.
"""

import os
import tempfile
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from faa.games import c4_solver, common, connect4

SIZES = (connect4.N_COLUMN_FEATURES, 6, 1)
DIM = common.n_weights(SIZES)


class Fitness:
    def __init__(self, games: int = 6, seed: int = 0, sizes: tuple[int, ...] = SIZES, pool=None, encoder=None, with_columns: bool = False):
        self.games, self.seed, self.sizes = games, seed, sizes
        self.encoder, self.with_columns = encoder, with_columns
        self.pool = pool or [connect4.random_policy, connect4.tactical_policy]

    def policy(self, w):
        if self.encoder is None:
            return connect4.column_net_policy(np.asarray(w), self.sizes)
        return connect4.latent_net_policy(np.asarray(w), self.sizes, self.encoder, self.with_columns)

    def __call__(self, w) -> float:
        policy, total, n = self.policy(w), 0.0, 0
        for k, opponent in enumerate(self.pool):
            rng = np.random.default_rng(self.seed + k)
            for g in range(2 * self.games):
                first = g % 2 == 0
                winner = connect4.play(policy, opponent, rng) if first else connect4.play(opponent, policy, rng)
                mine = 1 if first else 2
                total += 1.0 if winner == mine else 0.3 if winner == 0 else -1.0
                n += 1
        return -total / n


# ------------------------------------------------------------------------------------------------ the curriculum

R = connect4.R


class Model:
    """How a genome becomes a policy. `columns`: the six features of a column -> 6 -> 1, shared by the seven columns
    (49 weights). `after`: the frozen JEPA code (16) of the exact afterstate of each column -> 8 -> 1 (145 weights);
    `after+col`: that code plus the six column features -> 8 -> 1 (193 weights). The encoder is NumPy, loaded lazily from
    `c4_jepa.load(jepa_seed)` (so it travels to the workers as arrays)."""

    def __init__(self, kind: str = "columns", hidden: int = 6, jepa_seed: int = 0):
        if kind not in ("columns", "after", "after+col"):
            raise ValueError(f"unknown model {kind!r}")
        self.kind, self.jepa_seed, self._enc = kind, jepa_seed, None
        n_in = {"columns": connect4.N_COLUMN_FEATURES, "after": 16, "after+col": 16 + connect4.N_COLUMN_FEATURES}[kind]
        self.sizes = (n_in, hidden, 1)
        self.dim = common.n_weights(self.sizes)

    def encoder(self):
        if self._enc is None:
            from faa.games import c4_jepa

            self._enc = c4_jepa.load(self.jepa_seed)[0]
        return self._enc

    def encode(self, board, player) -> np.ndarray:
        """(7, n_in) inputs of one position."""
        feats = connect4.column_features(connect4.state_json(_Board(board), player)) if self.kind != "after" else None
        if self.kind == "columns":
            assert feats is not None
            return feats
        board = np.asarray(board)
        after, ok = np.zeros((connect4.COLS, *board.shape, 2), dtype=np.float32), np.zeros(connect4.COLS, bool)
        for c in range(connect4.COLS):
            if board[0, c] == 0:
                b = board.copy()
                b[np.flatnonzero(board[:, c] == 0)[-1], c] = player
                after[c], ok[c] = np.stack([b == player, b == 3 - player], -1), True
        z = np.zeros((connect4.COLS, 16), dtype=np.float32)
        z[ok] = self.encoder()(after[ok])
        return z if feats is None else np.hstack([z, feats])

    def scores(self, w, X) -> np.ndarray:
        """(..., 7) scores of the columns from (..., 7, n_in) inputs."""
        X = np.asarray(X)
        return common.forward(w, X.reshape(-1, X.shape[-1]), self.sizes).reshape(X.shape[:-1])

    def policy(self, w):
        w = np.asarray(w)
        if self.kind == "columns":
            return connect4.column_net_policy(w, self.sizes)

        def policy(game, player, rng) -> int:
            legal = game.valid_actions()
            return legal[int(np.argmax(self.scores(w, self.encode(game.board, player))[legal]))]

        return policy


class _Board:
    """Just enough of a game for `connect4.state_json`."""

    def __init__(self, board):
        self.board = np.asarray(board)


MODELS = {"columns": Model("columns", 6), "after": Model("after", 8), "after+col": Model("after+col", 8)}
GROUPS = ("opening", "tactics", "middle", "closing")
_PUZZLES: dict = {}


def _cache_dir() -> Path:
    path = Path(os.environ.get("TMPDIR") or tempfile.gettempdir()) / "faa"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _mixed_positions(seed: int, n_games: int) -> list:
    """(board, player) of every position of seeded games between mixed players (tactician, alpha-beta 2..4, random)."""
    rng = np.random.default_rng(seed)
    pool = [connect4.tactical_policy, c4_solver.ab_policy(2), c4_solver.ab_policy(3), c4_solver.ab_policy(4), connect4.random_policy]
    out = []
    for _ in range(n_games):
        policies = [pool[int(rng.integers(len(pool)))] for _ in range(2)]
        game = R.ConnectFour()
        while not game.over:
            out.append((game.board.copy(), game.turn))
            move = policies[game.turn - 1](game, game.turn, rng)
            if rng.random() < 0.1:  # noise: otherwise every game of a pair of deterministic players is the same
                move = connect4.random_policy(game, game.turn, rng)
            game.drop(move)
    return out


def _group(board, player) -> int:
    """0 opening (at most 6 discs), 1 tactics (a win, a forced block or a column that hands a win), 3 closing (28 discs
    or more), 2 middle."""
    discs = int((board != 0).sum())
    if discs <= 6:
        return 0
    game = R.ConnectFour(first=player)
    game.board = board.copy()
    f = connect4.column_features(connect4.state_json(game, player))
    if f[:, 0].any() or f[:, 1].any() or (f[:, 2] * f[:, 5]).any():
        return 1
    return 3 if discs >= 28 else 2


def make_puzzles(per_group: tuple[int, ...] = (100, 200, 150, 150), seed: int = 20260, depth: int = 6) -> dict:
    """About 600 distinct positions of mixed games, per group, with the columns that are optimal for the depth-6 solver."""
    seen, by_group = set(), [[], [], [], []]
    for board, player in _mixed_positions(seed, 600):
        key = (board.tobytes(), player)
        if key not in seen:
            seen.add(key)
            by_group[_group(board, player)].append((board, player))
    rng = np.random.default_rng(seed)
    rows = []
    for g, items in enumerate(by_group):
        take = rng.permutation(len(items))[: per_group[g]]
        rows += [(items[i][0], items[i][1], g) for i in sorted(take)]
    best = np.zeros((len(rows), connect4.COLS), dtype=bool)
    for r, (board, player, _) in enumerate(rows):
        best[r, list(c4_solver.best_moves(board, player, depth))] = True
    return {"boards": np.array([b for b, *_ in rows]), "players": np.array([p for _, p, _ in rows]), "best": best,
            "group": np.array([g for *_, g in rows])}


def puzzles(model: Model) -> dict:
    """The puzzles with the inputs of `model`; built once (cached in `$TMPDIR/faa/c4_puzzles.npz`, deterministic)."""
    if model.kind not in _PUZZLES:
        path = _cache_dir() / "c4_puzzles.npz"
        if path.exists():
            raw = dict(np.load(path))
        else:
            raw = make_puzzles()
            tmp = path.with_suffix(f".{os.getpid()}.npz")
            np.savez_compressed(tmp, **raw)
            os.replace(tmp, path)
        X = np.array([model.encode(b, p) for b, p in zip(raw["boards"], raw["players"])])
        legal = raw["boards"][:, 0, :] == 0
        _PUZZLES[model.kind] = {"X": X, "legal": legal, "best": raw["best"], "group": raw["group"]}
    return _PUZZLES[model.kind]


def puzzle_scores(w, model: Model) -> tuple[np.ndarray, float]:
    """(share of positions answered with an optimal move per group, mean cross-entropy over the playable columns)."""
    P = puzzles(model)
    out = np.where(P["legal"], model.scores(w, P["X"]), -np.inf)
    pick = np.argmax(out, axis=1)
    ok = P["best"][np.arange(len(pick)), pick]
    z = out - out.max(axis=1, keepdims=True)
    logp = z - np.log(np.exp(z).sum(axis=1, keepdims=True))  # -inf on the columns that are not playable
    mass = np.exp(np.where(P["best"] & P["legal"], logp, -np.inf)).sum(axis=1)
    ce = float(-np.log(np.maximum(mass, 1e-12)).mean())
    return np.array([ok[P["group"] == g].mean() for g in range(4)]), ce


class Moves:
    """Session 1. Fitness = minus the mean of the four group accuracies + 0.1 x the cross-entropy of the optimal columns
    (the second term keeps a slope when accuracies are flat)."""

    def __init__(self, model: str = "columns", ce_weight: float = 0.1):
        self.model, self.ce_weight = MODELS[model], ce_weight
        puzzles(self.model)

    def __call__(self, w) -> float:
        acc, ce = puzzle_scores(w, self.model)
        return -float(acc.mean()) + self.ce_weight * ce


class NetOpponent:
    """A frozen network as an opponent (a member of the hall of fame)."""

    def __init__(self, w, model: str = "columns"):
        self.w, self.model, self._policy = np.asarray(w, dtype=float), model, None

    def __call__(self, game, player, rng):
        if self._policy is None:
            self._policy = MODELS[self.model].policy(self.w)
        return self._policy(game, player, rng)

    def __getstate__(self):  # the policy is a closure: rebuilt in the worker
        return {"w": self.w, "model": self.model, "_policy": None}


class CachedAB:
    """Alpha-beta opponent that remembers its answers (the same positions come back in every evaluation)."""

    def __init__(self, depth: int, noise: float = 0.0):
        self.depth, self.noise, self.table = depth, noise, {}

    def __call__(self, game, player, rng) -> int:
        legal = game.valid_actions()
        if self.noise and rng.random() < self.noise:
            return int(rng.choice(legal))
        key = (game.board.tobytes(), player)
        if key not in self.table:
            if len(self.table) > 200_000:
                self.table.clear()
            self.table[key] = sorted(c4_solver.best_moves(game.board, player, self.depth))
        return int(rng.choice(self.table[key]))

    def __getstate__(self):  # a pickled opponent starts with an empty memory
        return {"depth": self.depth, "noise": self.noise, "table": {}}


def _play(first, second, rng, opening=()) -> int:
    """One game with the plies of `opening` played first; returns the winner (0 draw)."""
    game = R.ConnectFour()
    for c in opening:
        game.drop(c)
    while not game.over:
        game.drop((first if game.turn == 1 else second)(game, game.turn, rng))
    return game.winner


def openings() -> list[tuple[int, int]]:
    """The 49 two-ply openings (every first and every second column)."""
    return [(a, b) for a in range(connect4.COLS) for b in range(connect4.COLS)]


class Tournament:
    """Session 2. `games` games per opponent and side against the pool (tactician, noisy alpha-beta depth 2, hall of
    fame), each from a random two-ply opening drawn from fixed seeds. Per game win +1, draw +0.3, loss -1.
    Fitness = minus (the mean game score + `moves_weight` x the mean puzzle accuracy)."""

    def __init__(self, hall: Sequence = (), model: str = "columns", games: int = 3, moves_weight: float = 0.5, seed: int = 0):
        self.model = MODELS[model]
        self.pool = [connect4.tactical_policy, CachedAB(2, 0.2)] + [NetOpponent(w, model) for w in hall]
        self.games, self.moves_weight, self.seed = games, moves_weight, seed
        puzzles(self.model)

    def __call__(self, w) -> float:
        policy, total, n = self.model.policy(w), 0.0, 0
        for k, opponent in enumerate(self.pool):
            rng = np.random.default_rng(self.seed + k)
            for g in range(2 * self.games):
                first = g % 2 == 0
                opening = tuple(int(c) for c in rng.integers(connect4.COLS, size=2))
                winner = _play(policy, opponent, rng, opening) if first else _play(opponent, policy, rng, opening)
                mine = 1 if first else 2
                total += 1.0 if winner == mine else 0.3 if winner == 0 else -1.0
                n += 1
        return -(total / n + self.moves_weight * float(puzzle_scores(w, self.model)[0].mean()))


def wdl_vs(policy, opponent, seed: int = 0) -> tuple[int, int, int]:
    """(wins, draws, losses) of `policy` against `opponent` from the 49 openings, as player 1 and as player 2 (98 games)."""
    rng = np.random.default_rng(seed)
    out = [0, 0, 0]
    for opening in openings():
        for first in (True, False):
            winner = _play(policy, opponent, rng, opening) if first else _play(opponent, policy, rng, opening)
            mine = 1 if first else 2
            out[0 if winner == mine else 1 if winner == 0 else 2] += 1
    return (out[0], out[1], out[2])


class Strong:
    """Session 3. Plays alpha-beta depth `depth` from the 49 openings on both sides (98 deterministic games).
    Fitness = loss share + 0.1 x (1 - win share): never flat, draws and wins still separate."""

    def __init__(self, model: str = "columns", depth: int = 4, seed: int = 1000):
        self.model, self.opponent, self.seed = MODELS[model], CachedAB(depth), seed

    def __call__(self, w) -> float:
        wins, draws, losses = wdl_vs(self.model.policy(w), self.opponent, self.seed)
        n = wins + draws + losses
        return losses / n + 0.1 * (1 - wins / n)


def judge(policy, seed: int = 5000) -> dict:
    """W/D/L (98 games each) against the tactician and alpha-beta depth 2, 4 and 6. Never used as a fitness; the seeds
    differ from `Strong` (they only decide ties among equal moves)."""
    opponents = {"tactician": connect4.tactical_policy, "ab2": CachedAB(2), "ab4": CachedAB(4), "ab6": CachedAB(6)}
    return {name: wdl_vs(policy, op, seed + k) for k, (name, op) in enumerate(opponents.items())}


_Q: dict = {}  # (pos, mask) -> {column: value at depth 4}; module-level, so it also persists inside a worker process


def column_values(board, player: int, depth: int = 4) -> dict:
    """Solver value of every playable column (cached by the bitboards of the position)."""
    key = (*c4_solver.to_bits(board, player), depth)
    if key not in _Q:
        if len(_Q) > 400_000:
            _Q.clear()
        _Q[key] = c4_solver._root(board, player, depth)
    return _Q[key]


class Regret:
    """Per-action fitness (spec F). The net plays the pool (tactician, alpha-beta 2 with noise .2, alpha-beta 4) from
    `n_openings` fixed openings on both sides. At each of its moves score(a) = (Q(a) - max Q) / cap in [-1, 0] with Q from
    the depth-4 solver; the last move also gets +1 for a win and -1 for a loss. Fitness = minus the mean score of the moves."""

    def __init__(self, model: str = "columns", n_openings: int = 4, cap: float = 50.0, depth: int = 4, seed: int = 0):
        self.model, self.cap, self.depth, self.seed = MODELS[model], cap, depth, seed
        self.pool = [connect4.tactical_policy, CachedAB(2, 0.2), CachedAB(4)]
        ops = openings()
        self.openings = [ops[i] for i in np.random.default_rng(seed).choice(len(ops), n_openings, replace=False)]

    def __call__(self, w) -> float:
        policy, total, n = self.model.policy(w), 0.0, 0
        for k, opponent in enumerate(self.pool):
            rng = np.random.default_rng(self.seed + k)
            for opening in self.openings:
                for first in (True, False):
                    seen = []

                    def net(game, player, rng_, seen=seen):
                        a = policy(game, player, rng_)
                        seen.append((game.board.copy(), player, a))
                        return a

                    winner = _play(net, opponent, rng, opening) if first else _play(opponent, net, rng, opening)
                    mine = 1 if first else 2
                    for i, (board, player, a) in enumerate(seen):
                        q = column_values(board, player, self.depth)
                        s = -min(max(q.values()) - q[a], self.cap) / self.cap
                        if i == len(seen) - 1:
                            s += 1.0 if winner == mine else -1.0 if winner else 0.0
                        total += s
                        n += 1
        return -total / max(n, 1)
