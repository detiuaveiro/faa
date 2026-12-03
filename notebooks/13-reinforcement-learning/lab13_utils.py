"""Helpers of Lab 13 (do not edit): the training loops around the functions you write, and the plots."""

import matplotlib.pyplot as plt
import numpy as np

from faa import rl


def train_table(update, on_policy: bool, episodes: int = 500, alpha: float = 0.5, eps: float = 0.1, seed: int = 0):
    """Learn the cliff walk with your update. Returns (Q, return per episode)."""
    env, rng = rl.CliffWalk(), np.random.default_rng(seed)
    Q, returns = np.zeros((48, 4)), np.zeros(episodes)
    for ep in range(episodes):
        s = env.start
        a = rl.epsilon_greedy(Q[s], eps, rng)
        for _ in range(1000):
            s2, r, done = env.step(s, a, rng)
            a2 = rl.epsilon_greedy(Q[s2], eps, rng)
            if on_policy:
                Q[s, a] = update(Q, s, a, r, s2, a2, done, alpha)
            else:
                Q[s, a] = update(Q, s, a, r, s2, done, alpha)
            returns[ep] += r
            s, a = s2, a2
            if done:
                break
    return Q, returns


def train_car(features, update, n_features: int, episodes: int = 150, alpha: float = 0.5 / 8, seed: int = 0):
    """Mountain car with your tile coding and your update. Returns the steps of every episode."""
    rng = np.random.default_rng(seed)
    w, steps = np.zeros((3, n_features)), []
    for _ in range(episodes):
        s = np.array([rng.uniform(-0.6, -0.4), 0.0])
        phi = features(s)
        a = int(np.argmax(w[:, phi].sum(axis=1)))
        for t in range(1, 2001):
            s, done = rl.mountaincar_step(s, a)
            phi2 = features(s)
            a2 = int(np.argmax(w[:, phi2].sum(axis=1)))
            update(w, phi, a, -1.0, phi2, a2, done, alpha)
            phi, a = phi2, a2
            if done:
                break
        steps.append(t)
    return np.array(steps)


def cartpole_return(policy, w: np.ndarray, episodes: int = 5, seed: int = 0) -> float:
    """Mean number of steps your policy(w, observations) keeps the pole up, over the same starts for every w."""
    rng = np.random.default_rng(seed)
    s = rl.cartpole_reset(episodes, rng)
    alive, total = np.ones(episodes, bool), np.zeros(episodes)
    for _ in range(500):
        s2, fallen = rl.cartpole_step(s, policy(w, s / np.array([2.4, 3.0, 0.21, 3.0])))
        total += alive
        alive &= ~fallen
        if not alive.any():
            break
        s = np.where(alive[:, None], s2, s)
    return float(total.mean())


def plot_curves(curves: dict, ylabel: str, window: int = 20):
    f, ax = plt.subplots(figsize=(7, 3))
    for name, values in curves.items():
        ax.plot(np.convolve(values, np.ones(window) / window, "valid"), label=name)
    ax.set(xlabel="episode", ylabel=ylabel)
    ax.legend()
    plt.show()
