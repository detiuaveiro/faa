"""Flappy Bird for reinforcement learning, on the rules of the `flappy-bird` repository (`game/backend/logic.py`).

The environment steps the same `World` as the aigf server and reads the same JSON state (`World.dump()`): the bird
`{px, py, v, a}` and the pipes `{px, py_t, py_b}` (x of the pipe, y of the top edge of the gap, y of its bottom
edge). A network never sees pixels: `features(state)` turns the JSON into a few numbers.
"""

import random

import numpy as np

from faa.games.common import FrameStack
from faa.games.loader import load

L = load("flappy-bird")
HEIGHT, WIDTH, DT = L.World(1).HEIGHT, L.World(1).WIDTH, 1 / 30
FLAP, GLIDE = 1, 0
N_FEATURES = 4
DY_UNIT = 25.0  # pixels: the gap centre is measured in units of a quarter of the gap, a bird is 42 px tall


def features(state: dict, uuid: str = "a") -> np.ndarray:
    """4 numbers of order one from the JSON state: height of the bird, its speed, the distance to the next pipe and the
    height of the gap centre relative to the bird, in units of 25 px. `uuid` is the key of the bird."""
    bird = state["players"][uuid]
    ahead = [p for p in state["pipes"] if p["px"] + 60 > bird["px"]]
    if not ahead:
        return np.array([bird["py"] / HEIGHT, bird["v"] / 25, 1.0, 0.0])
    p = ahead[0]
    centre = (p["py_t"] + p["py_b"]) / 2
    return np.array([bird["py"] / HEIGHT, bird["v"] / 25, (p["px"] - bird["px"]) / WIDTH, (centre - bird["py"]) / DY_UNIT])


class FlappyEnv:
    """One bird, one episode. `step(a)` with a = 1 (flap) or 0 (nothing) advances one frame.

    Reward per frame: `alive` (default +1) while alive minus `shaping` x the distance to the gap centre (in units of
    25 px: a denser signal, also a way to teach the wrong thing), `crash` (default -10) on the frame of the crash.
    `k` stacks the last k feature vectors, so that a network can see how things move; `use` picks the features
    (drop the speed, index 1, to see what a second frame brings back)."""

    def __init__(self, difficulty: int = 1, k: int = 1, crash: float = -10.0, shaping: float = 0.0, alive: float = 1.0,
                 max_steps: int = 2000, use: tuple = (0, 1, 2, 3)):  # fmt: skip
        self.difficulty, self.crash, self.shaping, self.alive, self.max_steps = difficulty, crash, shaping, alive, max_steps
        self.use = list(use)
        self.stack = FrameStack(k)
        self.n_features = len(self.use) * k

    def reset(self, seed: int | None = None) -> np.ndarray:
        random.seed(seed)
        self.world = L.World(difficulty=self.difficulty)
        self.world.add_player(1, "a")
        self.t = 0
        self.world.update(DT)  # creates the first pipe
        return self.stack.reset(features(self.world.dump())[self.use])

    def state(self) -> dict:
        """The JSON state exactly as the server sends it."""
        return self.world.dump()

    def step(self, action: int) -> tuple[np.ndarray, float, bool]:
        if action == FLAP:
            self.world.player_click(1)
        self.world.update(DT)
        self.world.update_highscore(DT)
        self.t += 1
        dead = bool(self.world.collisions())
        if dead:
            self.world.players.pop(1, None)
            return self.stack.stacked(), self.crash, True
        state = self.world.dump()
        x = features(state)
        reward = self.alive - self.shaping * abs(x[3])
        return self.stack.push(x[self.use]), reward, self.t >= self.max_steps


# ---------------------------------------------------------------- tile coding on two features (dy, v)


def tiles(x: np.ndarray, n_tilings: int, n_tiles: int, lo=(-4.8, -1.0), hi=(4.8, 1.0)) -> np.ndarray:
    """Tile coding of (dy, v): one active cell in each of `n_tilings` shifted grids of `n_tiles` x `n_tiles` cells
    (one more per side for the shifted grids); `x` is a feature vector of `FlappyEnv`, of which entries 3 and 1 are used."""
    unit = (np.array([x[3], x[1]]) - lo) / (np.array(hi) - lo) * n_tiles
    shift = np.arange(n_tilings)[:, None] * np.array([1, 3]) / n_tilings % 1
    cell = np.clip(np.floor(unit + shift).astype(int), 0, n_tiles)
    side = n_tiles + 1
    return np.arange(n_tilings) * side * side + cell[:, 0] * side + cell[:, 1]


def tile_sarsa(episodes: int = 300, n_tilings: int = 8, n_tiles: int = 16, alpha: float = 0.5, eps: float = 0.0,
               gamma: float = 0.99, seed: int = 0, max_steps: int = 1500):  # fmt: skip
    """Semi-gradient SARSA with a linear Q on tile features. Reward 0 per frame and -1 on the crash, so that a table
    that starts at zero is OPTIMISTIC: every action looks better than a crash until it has been tried, and the greedy
    bird explores without any random action. Returns (weights, frames survived per episode)."""
    rng = np.random.default_rng(seed)
    env = FlappyEnv(crash=-1.0, max_steps=max_steps)
    w = np.zeros((2, n_tilings * (n_tiles + 1) ** 2))
    lr = alpha / n_tilings
    survived = np.zeros(episodes, dtype=int)

    def choose(phi):
        q = w[:, phi].sum(axis=1)
        return int(rng.integers(2)) if rng.random() < eps else int(np.argmax(q))

    for ep in range(episodes):
        x = env.reset(seed=int(rng.integers(1 << 30)))
        phi = tiles(x, n_tilings, n_tiles)
        a = choose(phi)
        while True:
            x, r, done = env.step(a)
            r = r - 1.0 if r > 0 else r  # the +1 for living is dropped: only the crash is punished
            phi2 = tiles(x, n_tilings, n_tiles)
            a2 = choose(phi2)
            terminal = done and r < 0
            target = r + (0.0 if terminal else gamma * w[a2, phi2].sum())
            w[a, phi] += lr * (target - w[a, phi].sum())
            phi, a = phi2, a2
            if done:
                break
        survived[ep] = env.t
    return w, survived


def evaluate(act, seeds=range(1000, 1005), k: int = 1, max_steps: int = 1500, **env_kw) -> float:
    """Mean frames survived by a policy `act(obs) -> 0 or 1` on fixed new pipes (cap `max_steps`)."""
    total = 0
    for s in seeds:
        env = FlappyEnv(k=k, max_steps=max_steps, **env_kw)
        x = env.reset(seed=s)
        while True:
            x, _, done = env.step(int(act(x)))
            if done:
                break
        total += env.t
    return total / len(seeds)
