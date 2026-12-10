"""Fitness of a Frogger network: a small MLP on the 12 features of the JSON state (`faa.games.frogger.features`), one
output per move (stay, north, south, west, east), the largest output is played."""

import numpy as np

from faa.games import common, frogger

N_OUT = len(frogger.ACTIONS)


def sizes(hidden: int = 8, k: int = 1) -> tuple[int, ...]:
    return (frogger.N_FEATURES * k, hidden, N_OUT)


def run(w: np.ndarray, hidden: int = 8, k: int = 1, max_steps: int = 300, death: float = -5.0, speed: bool = True) -> dict:
    """One game with the network `w`; returns the score of the game, laps, lives left, decisions taken and the return."""
    sz = sizes(hidden, k)
    env = frogger.FroggerEnv(k=k, max_steps=max_steps, death=death, speed=speed)
    x, total = env.reset(), 0.0
    while True:
        x, r, done = env.step(int(np.argmax(common.forward(w, x, sz))))
        total += r
        if done:
            break
    g = env.game
    return {"score": g.score, "laps": g.laps, "lives": g.lives, "steps": env.t, "return": total, "high": g.high_score}


class Fitness:
    """MINIMISED: minus the return of one game (the game has no randomness) minus a small bonus per decision survived
    (`alive`), which separates networks that all score zero because they die at once or never leave the start."""

    def __init__(self, hidden: int = 8, k: int = 1, max_steps: int = 300, death: float = -5.0, alive: float = 0.0, speed: bool = True):
        self.hidden, self.k, self.max_steps, self.death, self.alive, self.speed = hidden, k, max_steps, death, alive, speed

    def __call__(self, w) -> float:
        r = run(np.asarray(w), self.hidden, self.k, self.max_steps, self.death, self.speed)
        return -(r["return"] + self.alive * r["steps"])
