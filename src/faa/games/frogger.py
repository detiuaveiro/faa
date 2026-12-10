"""Frogger for reinforcement learning, on the rules of the `si2-frogger` repository (`server/logic.py`).

The environment steps the same `Frogger` as the aigf server. The JSON state holds the frog `(frog_x, frog_y)`, the
lives, the score and the cars `{x, y, width, speed}` of six lanes (lanes 1-3 and 5-7; rows 0, 4 and 8 are safe).
`features(state)` looks at the lane in front of the frog, the one it stands on and the one behind.
One decision is taken every `STEP` frames: the frog needs that long between two moves.
"""

import numpy as np

from faa.games.common import FrameStack
from faa.games.loader import load

L = load("si2-frogger")
ACTIONS = ("STAY", "NORTH", "SOUTH", "WEST", "EAST")
STEP = 5  # frames per decision = the cooldown of the frog
DT = 1 / 30
LANES = (1, 2, 3, 5, 6, 7)
N_FEATURES = 12


def gap_to_cars(cars: list[dict], x: float, width: int, horizon: float = 3.0) -> tuple[float, float]:
    """(distance to the nearest car on the left, on the right) of cell `x` in a lane, in cells / `horizon`, in [0, 1]
    (1 = nothing near). The lane wraps around the screen, like the cars."""
    left = right = horizon
    for c in cars:
        for shift in (-width, 0, width):
            lo, hi = c["x"] + shift, c["x"] + shift + c["width"]
            if hi > x - 0.9 and lo < x + 1.9:
                return 0.0, 0.0  # on top of the frog
            if hi <= x - 0.9:
                left = min(left, x - 0.9 - hi)
            if lo >= x + 1.9:
                right = min(right, lo - x - 1.9)
    return left / horizon, right / horizon


def features(state: dict, speed: bool = True) -> np.ndarray:
    """12 numbers from the JSON state: progress (y), column (x), whether the row is safe, and for the lane ahead, the
    lane where the frog stands and the lane behind: distance to the nearest car on each side and the signed speed of the lane (direction and how fast)."""
    w, fx, fy = state["width"], state["frog_x"], state["frog_y"]
    lanes: dict[int, list] = {}
    for c in state["obstacles"]:
        lanes.setdefault(c["y"], []).append(c)
    out = [fy / (state["height"] - 1), fx / (w - 1), float(fy in (0, 4, 8))]
    for row in (fy + 1, fy, fy - 1):
        cars = lanes.get(row, [])
        left, right = gap_to_cars(cars, fx, w) if cars else (1.0, 1.0)
        out += [left, right, (cars[0]["speed"] / 1.8 if speed else float(np.sign(cars[0]["speed"]))) if cars else 0.0]
    return np.array(out)


class FroggerEnv:
    """One frog, three lives. `step(a)` with `a` an index of `ACTIONS` advances `STEP` frames.

    Reward: the change of the game score (+10 per new row, laps worth 100) with -5 per lost life. Episodes end at
    game over or after `max_steps` decisions. `k` stacks the last k feature vectors."""

    def __init__(self, k: int = 1, max_steps: int = 300, death: float = -5.0, speed: bool = True):
        self.k, self.max_steps, self.death, self.speed = k, max_steps, death, speed
        self.stack = FrameStack(k)
        self.n_features = N_FEATURES * k

    def reset(self, seed: int | None = None) -> np.ndarray:
        self.game = L.Frogger()
        self.t, self.last_score = 0, 0
        return self.stack.reset(features(self.game.get_state(), self.speed))

    def state(self) -> dict:
        return self.game.get_state()

    def step(self, action: int) -> tuple[np.ndarray, float, bool]:
        g = self.game
        lives = g.lives
        if action:
            g.move_frog(ACTIONS[action], ignore_cooldown=True)
        for _ in range(STEP):
            g.update(DT)
        g.frames_since_last_move = g.move_cooldown_frames
        self.t += 1
        reward = (g.score - self.last_score) + self.death * (lives - g.lives)
        self.last_score = g.score
        return self.stack.push(features(g.get_state(), self.speed)), float(reward), g.game_over or self.t >= self.max_steps
