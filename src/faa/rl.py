"""Reinforcement learning from scratch (Class 13): four small worlds, one per kind of state and action space, and the
methods that fit each of them.

| world        | states     | actions    | methods here                                                    |
|:-------------|:-----------|:-----------|:----------------------------------------------------------------|
| CliffWalk    | discrete   | discrete   | value iteration, Q-learning, SARSA, double Q-learning           |
| Putting      | discrete   | continuous | Q-learning on action bins, evolution of one strength per state  |
| mountain car | continuous | discrete   | tile-coding SARSA                                               |
| cart-pole    | continuous | discrete   | DQN, REINFORCE, neuroevolution                                  |
| pendulum     | continuous | continuous | DQN on torque bins, DDPG, neuroevolution                        |

Mountain car, cart-pole and pendulum use the equations of Gymnasium's classic-control environments, written on batches
(one row per agent) so that a whole population is simulated at once.
"""

import numpy as np

# ---------------------------------------------------------------- discrete states, discrete actions

MOVES = ((-1, 0), (0, 1), (1, 0), (0, -1))  # up, right, down, left


class CliffWalk:
    """Sutton and Barto, Example 6.6: 4 x 12 grid, start bottom left, goal bottom right, the cells between are a cliff.

    Reward -1 per step, -100 for the cliff (back to the start). With probability `slip` the move is a random one."""

    rows, cols = 4, 12
    n_states, n_actions = 48, 4
    start, goal = 36, 47

    def __init__(self, slip: float = 0.0):
        self.slip = slip

    def move(self, s: int, a: int) -> tuple[int, float, bool]:
        r, c = divmod(s, self.cols)
        r = min(max(r + MOVES[a][0], 0), self.rows - 1)
        c = min(max(c + MOVES[a][1], 0), self.cols - 1)
        if r == self.rows - 1 and 0 < c < self.cols - 1:
            return self.start, -100.0, False
        s2 = r * self.cols + c
        return s2, -1.0, s2 == self.goal

    def step(self, s: int, a: int, rng: np.random.Generator) -> tuple[int, float, bool]:
        if self.slip and rng.random() < self.slip:
            a = int(rng.integers(4))
        return self.move(s, a)


def value_iteration(env: CliffWalk, gamma: float = 1.0, tol: float = 1e-9) -> tuple[np.ndarray, int]:
    """Q* from the known model: Bellman optimality backups until nothing changes. Returns (Q, sweeps)."""
    Q = np.zeros((env.n_states, 4))
    for sweep in range(1, 10_000):
        V = Q.max(axis=1)
        V[env.goal] = 0.0
        new = np.zeros_like(Q)
        for s in range(env.n_states):
            outcomes = [env.move(s, a) for a in range(4)]
            value = np.array([r + gamma * V[s2] for s2, r, _ in outcomes])
            new[s] = (1 - env.slip) * value + env.slip * value.mean()
        if np.abs(new - Q).max() < tol:
            return new, sweep
        Q = new
    return Q, sweep


def epsilon_greedy(q: np.ndarray, eps: float, rng: np.random.Generator) -> int:
    if rng.random() < eps:
        return int(rng.integers(len(q)))
    return int(rng.choice(np.flatnonzero(q == q.max())))


def tabular(env: CliffWalk, method: str = "q", episodes: int = 500, alpha: float = 0.5, gamma: float = 1.0,
            eps: float = 0.1, seed: int = 0, max_steps: int = 1000) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
    """`method` is "q" (off-policy), "sarsa" (on-policy) or "double" (two tables). Returns (Q, return per episode)."""
    rng = np.random.default_rng(seed)
    Q = np.zeros((env.n_states, 4))
    Q2 = np.zeros_like(Q)
    returns = np.zeros(episodes)
    for ep in range(episodes):
        s = env.start
        a = epsilon_greedy(Q[s] + Q2[s], eps, rng)
        for _ in range(max_steps):
            s2, r, done = env.step(s, a, rng)
            a2 = epsilon_greedy(Q[s2] + Q2[s2], eps, rng)
            if method == "double":
                first, other = (Q, Q2) if rng.random() < 0.5 else (Q2, Q)
                target = r + (0.0 if done else gamma * other[s2, int(np.argmax(first[s2]))])
                first[s, a] += alpha * (target - first[s, a])
            else:
                boot = Q[s2].max() if method == "q" else Q[s2, a2]
                Q[s, a] += alpha * (r + (0.0 if done else gamma * boot) - Q[s, a])
            returns[ep] += r
            s, a = s2, a2
            if done:
                break
    return (Q + Q2) / (2 if method == "double" else 1), returns


def greedy_path(env: CliffWalk, Q: np.ndarray, max_steps: int = 100) -> list[int]:
    path = [env.start]
    for _ in range(max_steps):
        s2, _, done = env.move(path[-1], int(np.argmax(Q[path[-1]])))
        path.append(s2)
        if done:
            break
    return path


# ---------------------------------------------------------------- discrete states, continuous actions


class Putting:
    """Mini golf on a line. State: distance to the hole in whole cells, 1..10. Action: stroke strength in [0, 1].

    The ball rolls round(12 a + noise) cells towards the hole (and may roll past it). Reward -1 per stroke."""

    n_states = 11  # 0 is the hole

    def __init__(self, noise: float = 0.6, max_strokes: int = 20):
        self.noise, self.max_strokes = noise, max_strokes

    def step(self, s: np.ndarray, a: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        roll = np.rint(12.0 * np.clip(a, 0, 1) + self.noise * rng.standard_normal(np.shape(s))).astype(int)
        return np.minimum(np.abs(s - roll), 10)

    def strokes(self, policy: np.ndarray, episodes: int = 200, seed: int = 0) -> np.ndarray:
        """Mean strokes of every row of `policy` (P, 10), one strength per state, over the same random numbers."""
        policy = np.atleast_2d(policy)
        rng = np.random.default_rng(seed)
        starts = rng.integers(1, 11, episodes)
        noise = rng.standard_normal((self.max_strokes, episodes))
        s = np.tile(starts, (len(policy), 1))
        count = np.zeros_like(s, dtype=float)
        rows = np.arange(len(policy))[:, None]
        for t in range(self.max_strokes):
            a = np.clip(policy[rows, np.maximum(s, 1) - 1], 0, 1)
            nxt = np.minimum(np.abs(s - np.rint(12 * a + self.noise * noise[t]).astype(int)), 10)
            count += s > 0
            s = np.where(s > 0, nxt, 0)
        return count.mean(axis=1)

    def q_learning(self, n_bins: int = 13, episodes: int = 3000, alpha: float = 0.1, eps: float = 0.1, seed: int = 0):
        """Q-learning on `n_bins` equally spaced strengths. Returns (strength per state, Q, strokes per episode)."""
        rng = np.random.default_rng(seed)
        bins = np.linspace(0, 1, n_bins)
        Q = np.zeros((11, n_bins))
        history = np.zeros(episodes)
        for ep in range(episodes):
            s = int(rng.integers(1, 11))
            for _ in range(self.max_strokes):
                a = epsilon_greedy(Q[s], eps, rng)
                s2 = int(self.step(np.array(s), np.array(bins[a]), rng))
                Q[s, a] += alpha * (-1.0 + (Q[s2].max() if s2 else 0.0) - Q[s, a])
                history[ep] += 1
                s = s2
                if s == 0:
                    break
        return bins[Q[1:].argmax(axis=1)], Q, history


# ---------------------------------------------------------------- continuous states (batched, Gymnasium equations)


def cartpole_reset(n: int, rng: np.random.Generator) -> np.ndarray:
    return rng.uniform(-0.05, 0.05, (n, 4))


def cartpole_step(s: np.ndarray, a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """s: (n, 4) = position, velocity, angle, angular velocity; a: (n,) in {0, 1}. Returns (next state, fallen)."""
    x, v, th, w = s.T
    force = np.where(a == 1, 10.0, -10.0)
    cos, sin = np.cos(th), np.sin(th)
    temp = (force + 0.05 * w * w * sin) / 1.1
    th_acc = (9.8 * sin - cos * temp) / (0.5 * (4.0 / 3.0 - 0.1 * cos * cos / 1.1))
    x_acc = temp - 0.05 * th_acc * cos / 1.1
    nxt = np.stack([x + 0.02 * v, v + 0.02 * x_acc, th + 0.02 * w, w + 0.02 * th_acc], axis=1)
    fallen = (np.abs(nxt[:, 0]) > 2.4) | (np.abs(nxt[:, 2]) > 12 * np.pi / 180)
    return nxt, fallen


def pendulum_reset(n: int, rng: np.random.Generator) -> np.ndarray:
    return np.stack([rng.uniform(-np.pi, np.pi, n), rng.uniform(-1, 1, n)], axis=1)


def pendulum_obs(s: np.ndarray) -> np.ndarray:
    return np.stack([np.cos(s[:, 0]), np.sin(s[:, 0]), s[:, 1] / 8.0], axis=1)


def pendulum_step(s: np.ndarray, u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """s: (n, 2) = angle (0 is upright), angular velocity; u: (n,) torque in [-2, 2]. Returns (next state, reward)."""
    th, w = s.T
    u = np.clip(u, -2.0, 2.0)
    angle = (th + np.pi) % (2 * np.pi) - np.pi
    reward = -(angle**2 + 0.1 * w**2 + 0.001 * u**2)
    w2 = np.clip(w + (15.0 * np.sin(th) + 3.0 * u) * 0.05, -8.0, 8.0)
    return np.stack([th + w2 * 0.05, w2], axis=1), reward


def mountaincar_step(s: np.ndarray, a: int) -> tuple[np.ndarray, bool]:
    """s = (position, velocity), a in {0: left, 1: none, 2: right}; reward is -1 per step until position >= 0.5."""
    x, v = s
    v = min(max(v + (a - 1) * 0.001 - np.cos(3 * x) * 0.0025, -0.07), 0.07)
    x = min(max(x + v, -1.2), 0.6)
    if x <= -1.2:
        v = max(v, 0.0)
    return np.array([x, v]), bool(x >= 0.5)


def tiles(s: np.ndarray, n_tilings: int = 8, n_tiles: int = 8) -> np.ndarray:
    """Tile coding of a mountain-car state: one active cell in each of `n_tilings` shifted grids."""
    unit = (s - np.array([-1.2, -0.07])) / np.array([1.8, 0.14]) * n_tiles
    shift = np.arange(n_tilings)[:, None] * np.array([1, 3]) / n_tilings % 1
    cell = np.floor(unit + shift).astype(int)
    side = n_tiles + 1
    return np.arange(n_tilings) * side * side + cell[:, 0] * side + cell[:, 1]


def tile_sarsa(episodes: int = 200, n_tilings: int = 8, n_tiles: int = 8, alpha: float = 0.5, seed: int = 0,
               max_steps: int = 2000):  # fmt: skip
    """Semi-gradient SARSA with a linear Q on tile features, mountain car. Returns (weights, steps per episode)."""
    rng = np.random.default_rng(seed)
    w = np.zeros((3, n_tilings * (n_tiles + 1) ** 2))
    steps = np.zeros(episodes, dtype=int)
    lr = alpha / n_tilings
    for ep in range(episodes):
        s = np.array([rng.uniform(-0.6, -0.4), 0.0])
        phi = tiles(s, n_tilings, n_tiles)
        a = int(np.argmax(w[:, phi].sum(axis=1)))
        for t in range(1, max_steps + 1):
            s, done = mountaincar_step(s, a)
            phi2 = tiles(s, n_tilings, n_tiles)
            a2 = int(np.argmax(w[:, phi2].sum(axis=1)))
            target = -1.0 + (0.0 if done else w[a2, phi2].sum())
            w[a, phi] += lr * (target - w[a, phi].sum())
            phi, a = phi2, a2
            if done:
                break
        steps[ep] = t
    return w, steps


# ---------------------------------------------------------------- neuroevolution

SIZES = {"cartpole": (4, 8, 1), "pendulum": (3, 8, 1)}


def n_weights(sizes: tuple[int, ...]) -> int:
    return sum((i + 1) * o for i, o in zip(sizes[:-1], sizes[1:]))


def mlp_population(W: np.ndarray, X: np.ndarray, sizes: tuple[int, ...]) -> np.ndarray:
    """One tanh MLP per row of W (P, d), applied to X (P, K, inputs): output (P, K, outputs) in (-1, 1)."""
    at = 0
    for n_in, n_out in zip(sizes[:-1], sizes[1:]):
        M = W[:, at : at + n_in * n_out].reshape(len(W), n_in, n_out)
        at += n_in * n_out
        b = W[:, at : at + n_out][:, None, :]
        at += n_out
        X = np.tanh(X @ M + b)
    return X


def returns_of(W: np.ndarray, task: str, episodes: int = 5, steps: int | None = None, seed: int = 0) -> np.ndarray:
    """Mean return of every policy (row of W) over `episodes` starts; the same starts for every policy."""
    W = np.atleast_2d(W)
    P = len(W)
    rng = np.random.default_rng(seed)
    sizes = SIZES[task]
    if task == "cartpole":
        steps = steps or 500
        s = np.tile(cartpole_reset(episodes, rng), (P, 1))
        alive = np.ones(P * episodes, dtype=bool)
        total = np.zeros(P * episodes)
        scale = np.array([2.4, 3.0, 0.21, 3.0])
        for _ in range(steps):
            out = mlp_population(W, (s / scale).reshape(P, episodes, 4), sizes)
            s2, fallen = cartpole_step(s, (out.reshape(-1) > 0).astype(int))
            total += alive
            alive &= ~fallen
            if not alive.any():
                break
            s = np.where(alive[:, None], s2, s)
    else:
        steps = steps or 200
        s = np.tile(pendulum_reset(episodes, rng), (P, 1))
        total = np.zeros(P * episodes)
        for _ in range(steps):
            out = mlp_population(W, pendulum_obs(s).reshape(P, episodes, 3), sizes)
            s, r = pendulum_step(s, 2.0 * out.reshape(-1))
            total += r
    return total.reshape(P, episodes).mean(axis=1)


def evolve(task: str, init: str = "oblesa", n_pop: int = 30, n_iter: int = 40, bound: float = 5.0, episodes: int = 5,
           seed: int = 0) -> dict:  # fmt: skip
    """Differential evolution of the weights of a small MLP policy (pyBlindOpt).

    `init`: "oblesa" (Sobol, its quasi-opposites and ESS probes, which search neighbours with torann), "sobol" or
    "random". Every arm evaluates its initial points with the same objective; `evals` counts all of them."""
    import pyBlindOpt.de as de
    from pyBlindOpt import init as binit
    from pyBlindOpt import utils as butils

    sizes = SIZES[task]
    d = n_weights(sizes)
    bounds = np.tile([-bound, bound], (d, 1)).astype(float)
    count = [0]

    def objective(W):
        W = np.atleast_2d(W)
        count[0] += len(W)
        return -returns_of(W, task, episodes=episodes, seed=seed)

    rng = np.random.default_rng(seed)
    if init != "oblesa":
        n_iter += 3  # the 3 n_pop evaluations that OBLESA spends before the search: every arm has the same budget
    if init == "oblesa":
        pop = binit.oblesa(objective, bounds, population=butils.SobolSampler(rng), n_pop=n_pop, seed=seed, n_jobs=1)
    elif init == "sobol":
        pop = butils.SobolSampler(rng).sample(n_pop, bounds)
    else:
        pop = rng.uniform(-bound, bound, (n_pop, d))
    init_evals = count[0]
    history: list[tuple[int, float]] = [(init_evals or n_pop, float(returns_of(pop, task, episodes, seed=seed).max()))]

    def record(epoch, scores, population):
        history.append((count[0], float(-np.min(scores))))

    best, score = de.differential_evolution(objective, bounds, population=pop, n_iter=n_iter, n_pop=n_pop,
                                            variant="best/1/bin", F=0.5, cr=0.9, seed=seed, n_jobs=1, callback=record)  # fmt: skip
    return {"weights": np.asarray(best), "train": float(-score), "history": history, "evals": count[0],
            "init_evals": init_evals, "init_best": history[0][1], "d": d}  # fmt: skip
