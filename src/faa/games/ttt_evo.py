"""Fitness functions of the three sessions that evolve a tic-tac-toe network (Class 13).

    1. moves      the network must find the optimal move in positions that matter most: openings, forced wins and
                  blocks, and the last three moves (labels come from the exact solver);
    2. tournament it plays rounds against a pool (a one-move tactician, a noisy perfect agent and the champions of
                  the earlier rounds and sessions: the hall of fame), keeping the "moves" skill as a second term;
    3. perfect    it plays against the perfect agent, with all its tie-breaks, and the fitness is the share of
                  lost games in the exact game tree.

Every fitness is deterministic (fixed games, memoised tree), MINIMISED, and a module-level class so that pyBlindOpt can
send it to worker processes.
"""

import numpy as np

from faa.games import common, ttt


class Model:
    """How a genome becomes a policy: `raw` scores the nine cells from the 18 board indicators (one output per cell);
    `cells` scores each cell from nine features of that cell with one network shared by the nine cells."""

    def __init__(self, kind: str, hidden: int):
        self.kind = kind
        self.sizes = (ttt.N_FEATURES, hidden, 9) if kind == "raw" else (ttt.N_CELL_FEATURES, hidden, 1)
        self.dim = common.n_weights(self.sizes)

    def encode(self, cells, player):
        state = ttt.state_json(cells, player)
        return ttt.features(state) if self.kind == "raw" else ttt.cell_features(state)

    def scores(self, w, X):
        out = common.forward(w, X, self.sizes)
        return out if self.kind == "raw" else out[..., 0]

    def policy(self, w):
        make = ttt.net_policy if self.kind == "raw" else ttt.cell_net_policy
        return make(np.asarray(w), self.sizes)


MODELS = {"raw": Model("raw", 12), "cells": Model("cells", 6), "cells8": Model("cells", 8), "raw24": Model("raw", 24)}
_PUZZLES: dict = {}


def make_puzzles(model: Model) -> dict:
    """Positions with the set of optimal moves, in three groups: opening (at most 2 marks), tactics (a win or a block
    is forced) and closing (6 or more marks). Encoded as arrays so that a network answers all at once."""
    rows = []
    for cells, p in ttt.reachable():
        marks, game = sum(1 for c in cells if c), ttt.R.TicTacToe.from_cells(cells, p)
        tactic = bool(game.winning_moves(p) or game.winning_moves(3 - p))
        group = 0 if marks <= 2 else 1 if tactic else 2 if marks >= 6 else None
        if group is not None:
            rows.append((cells, p, group, ttt.solve(cells, p)[1]))
    X = np.array([model.encode(c, p) for c, p, _, _ in rows])
    legal = np.array([[c[i] == 0 for i in range(9)] for c, *_ in rows])
    best = np.zeros((len(rows), 9), dtype=bool)
    for r, (_, _, _, moves) in enumerate(rows):
        best[r, list(moves)] = True
    return {"X": X, "legal": legal, "best": best, "group": np.array([g for *_, g, _ in rows])}


def puzzles(model: Model) -> dict:
    if model.kind + str(model.sizes) not in _PUZZLES:
        _PUZZLES[model.kind + str(model.sizes)] = make_puzzles(model)
    return _PUZZLES[model.kind + str(model.sizes)]


def puzzle_scores(w: np.ndarray, model: Model) -> np.ndarray:
    """Share of positions answered with an optimal move, per group (opening, tactics, closing)."""
    P = puzzles(model)
    out = model.scores(w, P["X"])
    pick = np.argmax(np.where(P["legal"], out, -np.inf), axis=1)
    ok = P["best"][np.arange(len(pick)), pick]
    return np.array([ok[P["group"] == g].mean() for g in range(3)])


class Moves:
    """Session 1. Fitness = minus the mean of the three group accuracies."""

    def __init__(self, model: str = "cells"):
        self.model = MODELS[model]

    def __call__(self, w) -> float:
        return -float(puzzle_scores(w, self.model).mean())


class NetOpponent:
    """A frozen network as an opponent (a member of the hall of fame)."""

    def __init__(self, w, model: str):
        self.policy = MODELS[model].policy(w)

    def __call__(self, cells, player, rng):
        return self.policy(cells, player, rng)


class Tournament:
    """Session 2. Plays `games` games per opponent and side against the pool (tactician, noisy perfect agent, hall of
    fame). Per game: win +1, draw +0.4, loss -1 (a draw is worth little: a draw against a weak opponent is a miss).
    Fitness = minus (the mean game score + `moves_weight` x the moves accuracy)."""

    def __init__(self, hall: list, model: str = "cells", games: int = 6, moves_weight: float = 0.5, seed: int = 0):
        self.model = MODELS[model]
        self.pool = [ttt.tactical_policy, ttt.noisy_perfect(0.25)] + [NetOpponent(w, model) for w in hall]
        self.games, self.moves_weight, self.seed = games, moves_weight, seed

    def __call__(self, w) -> float:
        policy, total, n = self.model.policy(w), 0.0, 0
        for k, opponent in enumerate(self.pool):
            rng = np.random.default_rng(self.seed + k)
            for g in range(2 * self.games):
                as_x = g % 2 == 0
                winner = ttt.play(policy, opponent, rng) if as_x else ttt.play(opponent, policy, rng)
                mine = 1 if as_x else 2
                total += 1.0 if winner == mine else 0.4 if winner == 0 else -1.0
                n += 1
        return -(total / n + self.moves_weight * float(puzzle_scores(w, self.model).mean()))


class Perfect:
    """Session 3. Exact tree against the perfect agent (all its tie-breaks), as X and as O.
    Fitness = the share of lost leaves + `any_weight` x the share lost against ANY opponent (a smoother signal)."""

    def __init__(self, model: str = "cells", any_weight: float = 0.5):
        self.model, self.any_weight = MODELS[model], any_weight

    def __call__(self, w) -> float:
        policy = self.model.policy(w)
        loss = float(np.mean([ttt.judge(policy, "optimal")[s]["loss_share"] for s in "XO"]))
        if not self.any_weight:
            return loss
        return loss + self.any_weight * float(np.mean([ttt.judge(policy, "any")[s]["loss_share"] for s in "XO"]))
