"""Battleship for reinforcement learning, on the rules of the `si2-battleship` repository (`backend/rules.py`).

One agent fires at a hidden random fleet; the reward is to sink it with few shots. The agent sees what an aigf agent
sees: its shots `my_shots[y][x]` (0 unknown, 1 miss, 2 hit), the result of the last shot and the ships still afloat
(`enemy_fleet`). The action is a cell, so a table is hopeless (3^100 states) and a network with 100 outputs is
wasteful: `cell_features` describes EACH cell with a few numbers and one small network scores every cell with the
same weights; the agent fires at the best-scoring cell that is still unknown.
"""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from faa.games.loader import load

R = load("si2-battleship")
SIZE, FLEET = R.SIZE, R.FLEET
N_FEATURES = 6
UNKNOWN, MISS, HIT = 0, 1, 2


class Tracker:
    """Reads the JSON state of an agent and remembers which hits belong to ships already sunk (the server only says
    `hit`, and `sunk` for the last shot)."""

    def __init__(self):
        self.resolved = np.zeros((SIZE, SIZE), dtype=bool)

    def update(self, shots: np.ndarray, last: dict | None) -> None:
        if not last or last.get("result") != "sunk":
            return
        n, x, y = FLEET[last["ship"]], last["x"], last["y"]
        best = None
        for dx, dy in ((1, 0), (0, 1)):
            for start in range(-(n - 1), 1):
                cells = [(x + (start + i) * dx, y + (start + i) * dy) for i in range(n)]
                if all(0 <= cx < SIZE and 0 <= cy < SIZE and shots[cy, cx] == HIT and not self.resolved[cy, cx] for cx, cy in cells):
                    best = cells if best is None else best
        for cx, cy in best or []:
            self.resolved[cy, cx] = True


def density(shots: np.ndarray, fleet: dict, resolved: np.ndarray) -> np.ndarray:
    """How many placements of the ships still afloat cover each cell. A placement may not cross a miss or a resolved
    hit; one that covers an open hit counts 10 times (a hit says: a ship is here)."""
    open_hit = (shots == HIT) & ~resolved
    blocked = (shots == MISS) | resolved
    out = np.zeros((SIZE, SIZE))
    for n in fleet.values():
        for axis in (0, 1):
            b = blocked if axis else blocked.T
            h = open_hit if axis else open_hit.T
            windows = SIZE - n + 1
            free = ~sliding_window_view(b, n, axis=1).any(axis=-1)  # (SIZE, windows): no miss or resolved hit inside
            weight = free * (1 + 9 * sliding_window_view(h, n, axis=1).any(axis=-1))
            acc = np.zeros((SIZE, SIZE))
            for i in range(n):
                acc[:, i : i + windows] += weight
            out += acc if axis else acc.T
    return out


def cell_features(state: dict, tracker: Tracker) -> np.ndarray:
    """(100, 6) features of the JSON state, one row per cell: how likely a ship is there (placement density), whether
    a neighbour is an open hit, how long a straight line of open hits ends next to it, the parity of the cell, its
    distance to the centre and whether it is still unknown (the action mask is the last column)."""
    shots = np.asarray(state["my_shots"])
    tracker.update(shots, state.get("last_result"))
    dens = density(shots, state["enemy_fleet"], tracker.resolved)
    open_hit = ((shots == HIT) & ~tracker.resolved).astype(float)
    pad = np.pad(open_hit, 1)
    neighbours = pad[:-2, 1:-1] + pad[2:, 1:-1] + pad[1:-1, :-2] + pad[1:-1, 2:]
    line = np.zeros((SIZE, SIZE))  # longest straight run of open hits that ends right next to the cell (ship goes on)
    wide = np.pad(open_hit, 4)
    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        alive, n = np.ones((SIZE, SIZE), dtype=bool), np.zeros((SIZE, SIZE))
        for k in range(1, 5):
            alive &= wide[4 + k * dy : 4 + k * dy + SIZE, 4 + k * dx : 4 + k * dx + SIZE] > 0
            n += alive
        line = np.maximum(line, n)
    ys, xs = np.mgrid[0:SIZE, 0:SIZE]
    parity = ((xs + ys) % 2).astype(float)
    centre = np.hypot(xs - 4.5, ys - 4.5) / 6.4
    total = dens.sum() or 1.0
    unknown = (shots == UNKNOWN).astype(float)
    F = np.stack([dens / total * 100, neighbours / 4, line / 4, parity, centre, unknown], axis=-1)
    return F.reshape(SIZE * SIZE, N_FEATURES)


class BattleshipEnv:
    """One fleet, one agent. `step(cell)` (cell = 10 y + x) fires and returns (state JSON, reward, done).

    Reward: -1 per shot (so the return is minus the number of shots), `hit_bonus` extra for a hit if you want to
    shape it. The episode ends when the fleet is sunk; a repeated cell is an invalid shot and is counted as one."""

    def __init__(self, hit_bonus: float = 0.0):
        self.hit_bonus = hit_bonus

    def reset(self, seed: int | None = None) -> dict:
        rng = R.make_rng(seed)
        self.ships, self.health = R.place_fleet(rng)
        self.shots = R.empty_shots()
        self.fired, self.last = 0, None
        self.tracker = Tracker()
        return self.state()

    def state(self) -> dict:
        """What an aigf agent receives (the opponent's ships are not in it)."""
        afloat = {k: FLEET[k] for k, hp in self.health.items() if hp > 0}
        return {"my_shots": self.shots, "enemy_fleet": afloat, "last_result": self.last}

    def step(self, cell: int) -> tuple[dict, float, bool]:
        self.last = R.fire(self.ships, self.health, self.shots, cell % SIZE, cell // SIZE)
        self.fired += 1
        done = not any(hp > 0 for hp in self.health.values())
        reward = -1.0 + (self.hit_bonus if self.last["result"] in ("hit", "sunk") else 0.0)
        return self.state(), reward, done


def play(policy, seed: int, max_shots: int = 100) -> int:
    """Shots needed to sink a fleet (`policy(state, tracker) -> cell`); `max_shots` if it gets stuck."""
    env = BattleshipEnv()
    state, tracker = env.reset(seed), env.tracker
    while env.fired < max_shots:
        state, _, done = env.step(policy(state, tracker))
        if done:
            return env.fired
    return max_shots


def random_policy_factory(seed: int = 0):
    rng = np.random.default_rng(seed)

    def policy(state, tracker) -> int:
        free = np.flatnonzero(np.asarray(state["my_shots"]).ravel() == UNKNOWN)
        return int(rng.choice(free))

    return policy


def density_policy(state, tracker) -> int:
    """The strongest hand-made rule: fire where the most placements overlap (the net has to find this, or better)."""
    F = cell_features(state, tracker)
    return int(np.argmax(np.where(F[:, 5] > 0, F[:, 0], -np.inf)))


def net_policy_factory(w: np.ndarray, sizes: tuple[int, ...]):
    """The cell-scoring network as a policy: score the 100 cells with the same weights, fire at the best unknown one."""
    from faa.games import common

    def policy(state, tracker) -> int:
        F = cell_features(state, tracker)
        scores = common.forward(w, F[:, : sizes[0]], sizes).ravel()
        return int(np.argmax(np.where(F[:, 5] > 0, scores, -np.inf)))

    return policy


def planes(state: dict, tracker: Tracker) -> np.ndarray:
    """(10, 10, 3) planes of the JSON state for `boardae`: misses, open hits (not yet part of a sunk ship), unknown."""
    shots = np.asarray(state["my_shots"])
    return np.stack([shots == MISS, (shots == HIT) & ~tracker.resolved, shots == UNKNOWN], -1).astype("float32")


def ship_map(env: "BattleshipEnv") -> np.ndarray:
    """The hidden target of the predictor: 1 where a ship is (100 numbers)."""
    return np.array([[0.0 if c == 0 else 1.0 for c in row] for row in env.ships], dtype="float32").ravel()


def predictor_policy_factory(w: np.ndarray, sizes: tuple[int, ...], encoder, head, columns: tuple[int, ...] = (1, 2, 3, 4), use_map: bool = True):
    """Cell-scoring network on simple features `columns` of `cell_features` plus (if `use_map`) the ship probability that
    the encoder-and-head predicts for the cell: the net sees the world through the learned code, not through a hand-made
    placement count."""
    from faa.games import common

    def policy(state, tracker) -> int:
        F = cell_features(state, tracker)
        X = F[:, list(columns)]
        if use_map:
            p = head(encoder(planes(state, tracker)))
            X = np.hstack([X, p[:, None]])
        scores = common.forward(w, X, sizes).ravel()
        return int(np.argmax(np.where(F[:, 5] > 0, scores, -np.inf)))

    return policy


def collect_predictor_data(n_fleets: int = 300, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """(planes, ship maps) along games of the density rule and of a random player, with 15% random shots: what the
    encoder sees and the hidden fleet it has to predict."""
    rng = np.random.default_rng(seed)
    X, Y = [], []
    for f in range(n_fleets):
        env = BattleshipEnv()
        state = env.reset(1000 + f)
        y = ship_map(env)
        policy = density_policy if f % 2 else random_policy_factory(f)
        done = False
        while not done and env.fired < 100:
            X.append(planes(state, env.tracker))
            Y.append(y)
            free = np.flatnonzero(np.asarray(state["my_shots"]).ravel() == UNKNOWN)
            cell = policy(state, env.tracker) if rng.random() > 0.15 else int(rng.choice(free))
            state, _, done = env.step(cell)
    return np.array(X), np.array(Y)
