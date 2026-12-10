"""A JEPA world encoder for Connect Four (Class 13): the code `z` is learned by predicting the next code, not pixels.

Triples (s, a, s_a): a position, the column played, the position after it, all as planes (6, 7, 2) (mine, theirs) from
the point of view of the player who moves. Context encoder E: conv 3x3 x8, conv 3x3 x12, dense 16 tanh (the shape of
`boardae`). Target encoder: an exponential moving average of E (tau .99), no gradient. Predictor P: [z, one-hot a] ->
32 -> 16. Loss: MSE(P(E(s), a), E_t(s_a)) plus a VICReg variance + covariance term on the codes. VICReg and not SIGReg:
`z` is a tanh code in [-1, 1], which cannot match the N(0, 1) that SIGReg asks for, while a floor on the per-coordinate
standard deviation and a decorrelation penalty fit a bounded code. Training is plain JAX; the trained weights are cached
and read by the NumPy classes `Encoder` and `Predictor` (no Keras or JAX at call time, so process-pool workers can use
them). A decoder `z -> board`, fitted after training on the frozen codes, only serves to draw imagined boards.
"""

import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from faa.games import connect4 as c4

R = c4.R
LATENT = int(os.environ.get("C4_LATENT", 16))  # 16 is the spec; env override only for the S1b size ablation
FILTERS, HIDDEN, N_ACT = (8, 12), 32, c4.COLS
SHAPE = (c4.ROWS, c4.COLS, 2)
TAU = 0.99
CACHE = Path(os.environ.get("TMPDIR", "/tmp")) / "faa"


def weights_path(seed: int = 0) -> Path:
    tag = "" if LATENT == 16 else f"_z{LATENT}"
    return CACHE / f"c4_jepa_{seed}{tag}.npz"


# ------------------------------------------------------------------ data


def greedy2_policy(game, player, rng) -> int:
    """Two-ply greedy: the move that maximises the worst heuristic value after the opponent's best reply (a win counts
    1000); the heuristic counts open windows of three and two of each player. Stand-in for the alpha-beta policy."""
    best, best_v = [], -1e9
    for c in game.valid_actions():
        g = game.copy()
        g.drop(c)
        if g.winner:
            return c
        worst = 1e9
        for c2 in g.valid_actions() or [None]:
            h = g.copy()
            if c2 is not None:
                h.drop(c2)
            worst = min(worst, -1000.0 if h.winner else _heuristic(h.board, player))
        v = worst + 0.01 * rng.random()
        if v > best_v:
            best_v, best = v, [c]
    return best[0]


def _windows() -> np.ndarray:
    idx = []
    for r in range(c4.ROWS):
        for c in range(c4.COLS):
            for dr, dc in R.DIRECTIONS:
                cells = [(r + i * dr, c + i * dc) for i in range(4)]
                if all(0 <= a < c4.ROWS and 0 <= b < c4.COLS for a, b in cells):
                    idx.append([a * c4.COLS + b for a, b in cells])
    return np.array(idx)


_WINDOWS = _windows()


def _heuristic(board: np.ndarray, me: int) -> float:
    w = board.ravel()[_WINDOWS]
    mine, theirs = (w == me).sum(1), (w == 3 - me).sum(1)
    open_me, open_them = theirs == 0, mine == 0
    return float(5 * (open_me & (mine == 3)).sum() + (open_me & (mine == 2)).sum()
                 - 5 * (open_them & (theirs == 3)).sum() - (open_them & (theirs == 2)).sum())  # fmt: skip


def _policies() -> list:
    try:  # the alpha-beta solver, when it exists (S1a); else the two-ply greedy
        from faa.games import c4_solver

        return [c4.tactical_policy, c4.random_policy, c4_solver.ab_policy(2)]
    except ImportError:
        return [c4.tactical_policy, c4.random_policy, greedy2_policy]


def policy_name() -> str:
    return "ab_policy(2)" if _policies()[2] is not greedy2_policy else "greedy2 (no solver)"


def _games(args: tuple[int, int]) -> dict:
    """Worker: `n` seeded games between random pairs of policies (the mover also plays a random move 10% of the time).
    Returns, per move: planes before, action, planes after (mover's view), game id, and the position as a board."""
    seed, n = args
    rng = np.random.default_rng(seed)
    pols = _policies()
    s, a, sa, gid, boards, turns = [], [], [], [], [], []
    for g in range(n):
        pair = {1: pols[rng.integers(len(pols))], 2: pols[rng.integers(len(pols))]}
        game = R.ConnectFour()
        while not game.over:
            me = game.turn
            s.append(c4.planes(game, me))
            boards.append(game.board.copy())
            turns.append(me)
            col = c4.random_policy(game, me, rng) if rng.random() < 0.1 else pair[me](game, me, rng)
            game.drop(col)
            a.append(col)
            sa.append(c4.planes(game, me))
            gid.append(g)
    return {"s": np.array(s), "a": np.array(a), "sa": np.array(sa), "gid": np.array(gid),
            "board": np.array(boards, dtype=np.int8), "me": np.array(turns, dtype=np.int8)}  # fmt: skip


def collect(n_games: int, seed: int, jobs: int | None = None) -> dict:
    """Triples from `n_games` mixed games, deterministic given `seed` (chunks of 25 games, one seed each)."""
    chunks = [(seed * 100_003 + i, min(25, n_games - 25 * i)) for i in range((n_games + 24) // 25)]
    with ProcessPoolExecutor(jobs or 2, mp_context=mp.get_context("spawn")) as pool:
        parts = list(pool.map(_games, chunks))
    out = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    out["gid"] = np.concatenate([p["gid"] + 25 * i for i, p in enumerate(parts)])
    return out


# ------------------------------------------------------------------ NumPy inference


def _conv(x, k, b):
    win = sliding_window_view(x, k.shape[:2], axis=(1, 2))  # (N, H', W', C, kh, kw)
    y = np.einsum("nhwcij,ijco->nhwo", win, k) + b
    return np.where(y > 0, y, 0.2 * y)  # leaky ReLU, slope as in Keras


class Encoder:
    """`planes (6, 7, 2)` or `(N, 6, 7, 2)` -> `z (16,)` or `(N, 16)`. `which` is "enc" (context) or "tgt" (EMA)."""

    def __init__(self, w: dict, which: str = "enc"):
        self.k1, self.b1, self.k2, self.b2, self.wz, self.bz = (np.asarray(w[f"{which}_{n}"], np.float32)
                                                                for n in ("k1", "b1", "k2", "b2", "wz", "bz"))  # fmt: skip
        self.latent = self.wz.shape[1]

    def __call__(self, planes):
        x = np.asarray(planes, dtype=np.float32)
        single = x.ndim == 3
        x = x[None] if single else x
        z = np.tanh(_conv(_conv(x, self.k1, self.b1), self.k2, self.b2).reshape(len(x), -1) @ self.wz + self.bz)
        return z[0] if single else z


class Predictor:
    """`z (16,) or (N, 16)`, `a` column(s) -> predicted code of the position after playing `a` (same shape as z)."""

    def __init__(self, w: dict):
        self.w1, self.b1, self.w2, self.b2 = (np.asarray(w[f"pred_{n}"], np.float32) for n in ("w1", "b1", "w2", "b2"))

    def __call__(self, z, a):
        z = np.asarray(z, dtype=np.float32)
        single = z.ndim == 1
        z = z[None] if single else z
        onehot = np.eye(N_ACT, dtype=np.float32)[np.broadcast_to(np.asarray(a), len(z))]
        h = np.concatenate([z, onehot], axis=1) @ self.w1 + self.b1
        out = np.tanh(np.where(h > 0, h, 0.2 * h) @ self.w2 + self.b2)
        return out[0] if single else out


class Decoder:
    """`z` -> probabilities that a disc of mine / theirs sits in each cell, (..., 6, 7, 2): the imagined board."""

    def __init__(self, w: dict):
        self.w1, self.b1, self.w2, self.b2 = (np.asarray(w[f"dec_{n}"], np.float32) for n in ("w1", "b1", "w2", "b2"))

    def __call__(self, z):
        z = np.asarray(z, dtype=np.float32)
        h = z @ self.w1 + self.b1
        a = np.where(h > 0, h, 0.2 * h) @ self.w2 + self.b2
        return (1.0 / (1.0 + np.exp(-a))).reshape(*z.shape[:-1], *SHAPE)


# ------------------------------------------------------------------ JAX training


def _init(seed: int) -> dict:
    import jax

    ks = jax.random.split(jax.random.PRNGKey(seed), 5)

    def dense(k, n_in, n_out):
        return jax.random.normal(k, (n_in, n_out)) / np.sqrt(n_in)

    flat = (c4.ROWS - 4) * (c4.COLS - 4) * FILTERS[1]
    enc = {"k1": jax.random.normal(ks[0], (3, 3, 2, FILTERS[0])) / np.sqrt(18), "b1": np.zeros(FILTERS[0], np.float32),
           "k2": jax.random.normal(ks[1], (3, 3, FILTERS[0], FILTERS[1])) / np.sqrt(9 * FILTERS[0]),
           "b2": np.zeros(FILTERS[1], np.float32), "wz": dense(ks[2], flat, LATENT), "bz": np.zeros(LATENT, np.float32)}  # fmt: skip
    pred = {"w1": dense(ks[3], LATENT + N_ACT, HIDDEN), "b1": np.zeros(HIDDEN, np.float32),
            "w2": dense(ks[4], HIDDEN, LATENT), "b2": np.zeros(LATENT, np.float32)}  # fmt: skip
    return {"enc": enc, "pred": pred}


def _leaky(x):
    import jax.numpy as jnp

    return jnp.where(x > 0, x, 0.2 * x)


def _enc(p, x):
    import jax
    import jax.numpy as jnp

    dn = ("NHWC", "HWIO", "NHWC")
    for k, b in (("k1", "b1"), ("k2", "b2")):
        x = _leaky(jax.lax.conv_general_dilated(x, p[k], (1, 1), "VALID", dimension_numbers=dn) + p[b])
    return jnp.tanh(x.reshape(len(x), -1) @ p["wz"] + p["bz"])


def _pred(p, z, a):
    import jax
    import jax.numpy as jnp

    h = _leaky(jnp.concatenate([z, jax.nn.one_hot(a, N_ACT)], axis=1) @ p["w1"] + p["b1"])
    return jnp.tanh(h @ p["w2"] + p["b2"])


def _vicreg(z, floor: float = 0.5):
    """Variance (std of every coordinate above `floor`) and covariance (off-diagonal squared, per coordinate) terms."""
    import jax.numpy as jnp

    zc = z - z.mean(0)
    std = jnp.sqrt(zc.var(0) + 1e-4)
    cov = zc.T @ zc / (len(z) - 1)
    off = cov - jnp.diag(jnp.diag(cov))
    return jnp.mean(jnp.maximum(0.0, floor - std) ** 2), (off**2).sum() / z.shape[1]


def _step(params, tgt, m, v, t, s, a, sa, lr, var_w, cov_w):
    import jax
    import jax.numpy as jnp

    def loss_fn(p):
        z, z2 = _enc(p["enc"], s), _enc(p["enc"], sa)
        target = jax.lax.stop_gradient(_enc(tgt, sa))
        pred = jnp.mean((_pred(p["pred"], z, a) - target) ** 2)
        var, cov = _vicreg(jnp.concatenate([z, z2]))
        return pred + var_w * var + cov_w * cov, pred

    (loss, pred), grad = jax.value_and_grad(loss_fn, has_aux=True)(params)
    m = jax.tree.map(lambda a_, g: 0.9 * a_ + 0.1 * g, m, grad)
    v = jax.tree.map(lambda a_, g: 0.999 * a_ + 0.001 * g * g, v, grad)
    sm, sv = 1 - 0.9**t, 1 - 0.999**t
    params = jax.tree.map(lambda p, a_, b_: p - lr * (a_ / sm) / (jnp.sqrt(b_ / sv) + 1e-8), params, m, v)
    tgt = jax.tree.map(lambda a_, p: TAU * a_ + (1 - TAU) * p, tgt, params["enc"])
    return params, tgt, m, v, loss, pred


def train(data: dict, epochs: int = 30, batch: int = 256, lr: float = 2e-3, var_w: float = 5.0, cov_w: float = 1.0,
          seed: int = 0) -> tuple[dict, list[float]]:  # fmt: skip
    """Fit E, E_t and P on the triples; returns (flat weight dict for `Encoder`/`Predictor`, prediction loss per epoch)."""
    import jax
    import jax.numpy as jnp

    params = jax.tree.map(jnp.asarray, _init(seed))
    tgt = jax.tree.map(jnp.copy, params["enc"])
    m, v = (jax.tree.map(jnp.zeros_like, params) for _ in range(2))
    step = jax.jit(_step)
    s, a, sa = (jnp.asarray(data[k]) for k in ("s", "a", "sa"))
    rng = np.random.default_rng(seed)
    n_steps, t, hist = len(a) // batch, 0, []
    for _ in range(epochs):
        order = rng.permutation(len(a))
        total = 0.0
        for i in range(n_steps):
            idx = order[i * batch : (i + 1) * batch]
            t += 1
            warm = min(1.0, t / 200)
            params, tgt, m, v, _, pred = step(params, tgt, m, v, t, s[idx], a[idx], sa[idx], lr * warm, var_w, cov_w)
            total += float(pred)
        hist.append(total / n_steps)
    w = {f"enc_{k}": np.asarray(x) for k, x in params["enc"].items()}
    w |= {f"tgt_{k}": np.asarray(x) for k, x in tgt.items()}
    w |= {f"pred_{k}": np.asarray(x) for k, x in params["pred"].items()}
    return w, hist


def fit_decoder(w: dict, data: dict, epochs: int = 40, hidden: int = 64, seed: int = 0) -> dict:
    """Decoder `z -> board probabilities`, fitted on the FROZEN codes of E (positions and afterstates); returns the
    decoder weights as `dec_*` entries. The encoder never sees this loss."""
    import jax
    import jax.numpy as jnp

    enc = Encoder(w)
    X = np.concatenate([data["s"], data["sa"]])
    Z = np.concatenate([enc(data["s"]), enc(data["sa"])]).astype(np.float32)
    k1, k2 = jax.random.split(jax.random.PRNGKey(seed))
    p = {"w1": jax.random.normal(k1, (LATENT, hidden)) / np.sqrt(LATENT), "b1": jnp.zeros(hidden),
         "w2": jax.random.normal(k2, (hidden, int(np.prod(SHAPE)))) / np.sqrt(hidden), "b2": jnp.zeros(int(np.prod(SHAPE)))}  # fmt: skip

    def loss_fn(p, z, y):
        logit = _leaky(z @ p["w1"] + p["b1"]) @ p["w2"] + p["b2"]
        return jnp.mean(jnp.logaddexp(0, logit) - y * logit)  # binary cross-entropy

    @jax.jit
    def step(p, m, v, t, z, y):
        g = jax.grad(loss_fn)(p, z, y)
        m = jax.tree.map(lambda a, b: 0.9 * a + 0.1 * b, m, g)
        v = jax.tree.map(lambda a, b: 0.999 * a + 0.001 * b * b, v, g)
        p = jax.tree.map(lambda q, a, b: q - 2e-3 * (a / (1 - 0.9**t)) / (jnp.sqrt(b / (1 - 0.999**t)) + 1e-8), p, m, v)
        return p, m, v

    m, v = (jax.tree.map(jnp.zeros_like, p) for _ in range(2))
    Zj, Yj = jnp.asarray(Z), jnp.asarray(X.reshape(len(X), -1))
    rng, t = np.random.default_rng(seed), 0
    for _ in range(epochs):
        order = rng.permutation(len(Z))
        for i in range(len(Z) // 256):
            idx = order[i * 256 : (i + 1) * 256]
            t += 1
            p, m, v = step(p, m, v, t, Zj[idx], Yj[idx])
    return {f"dec_{k}": np.asarray(x) for k, x in p.items()}


def build(seed: int = 0, n_games: int = 2000, epochs: int = 30, force: bool = False) -> dict:
    """Trained weights of the JEPA (encoder, EMA target, predictor, decoder), cached to `$TMPDIR/faa/c4_jepa_<seed>.npz`."""
    path = weights_path(seed)
    if path.exists() and not force:
        return dict(np.load(path))
    t0 = time.time()
    data = collect(n_games, seed=seed)
    w, hist = train(data, epochs=epochs, seed=seed)
    w |= fit_decoder(w, data, seed=seed)
    w["meta"] = np.array([len(data["a"]), epochs, hist[-1], time.time() - t0])  # triples, epochs, final loss, seconds
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez(path, **w)
    return w


_LOADED: dict[int, dict] = {}


def load(seed: int = 0) -> tuple[Encoder, Predictor, Decoder]:
    """The three NumPy models of a trained seed (trains and caches it first if needed)."""
    if seed not in _LOADED:
        _LOADED[seed] = build(seed)
    w = _LOADED[seed]
    return Encoder(w), Predictor(w), Decoder(w)


def imagined_board(z, seed: int = 0) -> np.ndarray:
    """The board the decoder imagines from a code (or a predicted code): probabilities (6, 7, 2), mine and theirs."""
    return load(seed)[2](z)
