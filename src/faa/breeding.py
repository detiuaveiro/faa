"""Breeding on action rewards: a fitness that scores every move, and a crossover that keeps the best move of each parent.

A game agent is judged by whole games (win, draw, loss): one number per genome, and a crossover of two good genomes
is a blind mix of their weights. Here the world gives a reward for EVERY action in a set of probe positions (for a solved
game, the exact value of each move):

* `Probes` holds, per position, the features of each action (one row per action, scored by one shared network), which
  actions are legal and the reward of each action;
* `regret(w)` is the fitness: the mean over positions of (best reward - reward of the action the network picks), a
  smooth signal (a blunder costs more than a slip) that no win/draw/loss count has;
* `ActionCrossover` is a crossover for the pyBlindOpt `GA` (any callable `crossover(p1, p2, r_cross, rng)` works):
  on a sample of positions it asks each parent for its action, keeps for every position the action with the higher
  reward ("the best action of each parent") and trains the child toward those actions with a few gradient steps of a
  softmax cross-entropy (gradient-based breeding: the child inherits behaviour, not weights). The search is still
  gradient-free; the gradient only exists inside the operator and needs nothing but the reward table.

The network is the MLP of `faa.games.common` (genome layout W1 (out, in), b1, W2, b2, ..., tanh hidden units,
linear output), scoring one action per forward row.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def _unpack(w: np.ndarray, sizes: tuple[int, ...]) -> list[tuple[np.ndarray, np.ndarray]]:
    parts, begin = [], 0
    for i, o in zip(sizes[:-1], sizes[1:]):
        parts.append((w[begin : begin + o * i].reshape(o, i), w[begin + o * i : begin + o * i + o]))
        begin += o * i + o
    return parts


def forward(w: np.ndarray, X: np.ndarray, sizes: tuple[int, ...]) -> np.ndarray:
    """Scores of the rows of `X` (n, d) with tanh hidden units and a linear output (n, out)."""
    h = np.asarray(X, dtype=float)
    layers = _unpack(np.asarray(w, dtype=float), sizes)
    for k, (W, b) in enumerate(layers):
        h = h @ W.T + b
        if k < len(layers) - 1:
            h = np.tanh(h)
    return h


def grad(w: np.ndarray, X: np.ndarray, dout: np.ndarray, sizes: tuple[int, ...]) -> np.ndarray:
    """Gradient of a loss with respect to the genome, given `dout = dloss/dscores` (n, out) at the rows `X` (back-propagation)."""
    layers = _unpack(np.asarray(w, dtype=float), sizes)
    acts = [np.asarray(X, dtype=float)]
    for k, (W, b) in enumerate(layers):
        z = acts[-1] @ W.T + b
        acts.append(np.tanh(z) if k < len(layers) - 1 else z)
    out = np.zeros_like(np.asarray(w, dtype=float))
    delta = np.asarray(dout, dtype=float)
    ends = np.cumsum([o * i + o for i, o in zip(sizes[:-1], sizes[1:])])
    for k in range(len(layers) - 1, -1, -1):
        W, _ = layers[k]
        gW, gb = delta.T @ acts[k], delta.sum(axis=0)
        start = ends[k] - (W.size + W.shape[0])
        out[start : start + W.size] = gW.ravel()
        out[start + W.size : ends[k]] = gb
        if k:
            delta = (delta @ W) * (1.0 - acts[k] ** 2)
    return out


@dataclass
class Probes:
    """Positions with a reward for every action. `X` (n, A, d): features of each action; `legal` (n, A) bool;
    `reward` (n, A): the reward of each action (ignored where illegal)."""

    X: np.ndarray
    legal: np.ndarray
    reward: np.ndarray

    def __post_init__(self):
        self.reward = np.where(self.legal, self.reward, -np.inf)
        self.best = self.reward.max(axis=1)

    def __len__(self) -> int:
        return len(self.X)

    def scores(self, w, sizes, idx=slice(None)) -> np.ndarray:
        X = self.X[idx]
        n, A, d = X.shape
        return forward(w, X.reshape(n * A, d), sizes).reshape(n, A)

    def picks(self, w, sizes, idx=slice(None)) -> np.ndarray:
        """The action the network plays in each position: the legal one with the highest score."""
        return np.argmax(np.where(self.legal[idx], self.scores(w, sizes, idx), -np.inf), axis=1)

    def regret(self, w, sizes, idx=slice(None)) -> float:
        """Mean over positions of (best reward - reward of the picked action): 0 is a perfect player."""
        a = self.picks(w, sizes, idx)
        r = self.reward[idx]
        return float(np.mean(self.best[idx] - r[np.arange(len(a)), a]))

    def optimal_share(self, w, sizes) -> float:
        a = self.picks(w, sizes)
        return float(np.mean(self.reward[np.arange(len(a)), a] >= self.best))


class Regret:
    """Fitness (minimised): `Probes.regret` of the genome. A module-level class, so pyBlindOpt can send it to workers."""

    def __init__(self, probes: Probes, sizes: tuple[int, ...]):
        self.probes, self.sizes = probes, sizes

    def __call__(self, w) -> float:
        return self.probes.regret(w, self.sizes)


class ActionCrossover:
    """Crossover that keeps the best action of each parent (use as `bo.GA(..., crossover=ActionCrossover(...))`).

    For a sample of `sample` positions: action of parent 1, action of parent 2; the target is the one with the higher
    reward. Each child starts from one parent (the other parent for the second child, each nudged to the middle of
    the pair when `blend` > 0) and takes `steps` gradient steps of learning rate `lr` on the cross-entropy between
    `softmax(scores / temperature)` over the legal actions and the target action, weighted by the reward gap between the
    parents (positions where both agree or tie have weight 0). The child never gets worse on the positions where one
    parent was right and the other wrong: it learns exactly those. `self.calls` counts the children bred."""

    def __init__(self, probes: Probes, sizes: tuple[int, ...], steps: int = 6, lr: float = 0.3, sample: int = 256,
                 temperature: float = 0.5, blend: float = 0.5):  # fmt: skip
        self.probes, self.sizes, self.steps, self.lr, self.sample = probes, sizes, steps, lr, sample
        self.temperature, self.blend, self.calls = temperature, blend, 0

    def targets(self, p1, p2, idx):
        """(target actions, weights): the better of the two parent actions in every sampled position, and the reward gap."""
        P = self.probes
        a1, a2 = P.picks(p1, self.sizes, idx), P.picks(p2, self.sizes, idx)
        r = P.reward[idx]
        r1, r2 = r[np.arange(len(a1)), a1], r[np.arange(len(a2)), a2]
        return np.where(r1 >= r2, a1, a2), np.abs(r1 - r2)

    def train(self, start: np.ndarray, idx, target, weight) -> np.ndarray:
        P, w = self.probes, np.array(start, dtype=float)
        if not weight.any():
            return w
        X, legal = P.X[idx], P.legal[idx]
        n, A, d = X.shape
        for _ in range(self.steps):
            s = forward(w, X.reshape(n * A, d), self.sizes).reshape(n, A) / self.temperature
            s = np.where(legal, s, -np.inf)
            p = np.exp(s - s.max(axis=1, keepdims=True))
            p /= p.sum(axis=1, keepdims=True)
            onehot = np.zeros_like(p)
            onehot[np.arange(n), target] = 1.0
            dscore = (p - onehot) * (weight / max(weight.sum(), 1e-9))[:, None] / self.temperature
            w -= self.lr * grad(w, X.reshape(n * A, d), dscore.reshape(n * A, 1), self.sizes)
        return w

    def __call__(self, p1, p2, r_cross, rng=None):
        rng = rng or np.random.default_rng()
        p1, p2 = np.asarray(p1, dtype=float), np.asarray(p2, dtype=float)
        if rng.random() > r_cross:
            return [p1.copy(), p2.copy()]
        idx = rng.choice(len(self.probes), min(self.sample, len(self.probes)), replace=False)
        target, weight = self.targets(p1, p2, idx)
        mid = 0.5 * (p1 + p2)
        kids = [self.train((1 - self.blend) * p + self.blend * mid, idx, target, weight) for p in (p1, p2)]
        self.calls += 2
        return kids


# ---------------------------------------------------------------- tic-tac-toe: the exact value of every move


def ttt_probes(model=None, max_positions: int | None = None, seed: int = 0) -> Probes:
    """Every reachable tic-tac-toe position with the exact value of each move (+1 wins, 0 draws, -1 loses) from the
    solver, and the 11 cell features (`faa.games.ttt.cell_features`) of every cell. `model` is a `faa.games.ttt_evo.Model`
    of kind "cells" (default `MODELS["cells"]`: 11 inputs, 6 hidden, 1 output)."""
    from faa.games import ttt, ttt_evo, viewer

    model = model or ttt_evo.MODELS["cells"]
    perfect = viewer.perfect_model()
    assert perfect.scores is not None
    positions = [(c, p) for c, p in ttt.reachable() if not (ttt.R.line_winner(c) or all(c))]
    if max_positions and len(positions) > max_positions:
        positions = [positions[i] for i in np.random.default_rng(seed).choice(len(positions), max_positions, replace=False)]
    X = np.array([model.encode(c, p) for c, p in positions])
    legal = np.array([[c[i] == 0 for i in range(9)] for c, _ in positions])
    reward = np.array([np.nan_to_num(perfect.scores(c, p), nan=0.0) for c, p in positions])
    return Probes(X, legal, reward)
