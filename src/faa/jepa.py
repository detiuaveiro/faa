"""A small Vision-Transformer JEPA (Class 12) in plain JAX, on 8 x 8 digits cut into 16 patches of 2 x 2 pixels.

Three networks: a context encoder, a predictor and a target encoder (an exponential moving average of the context
encoder, with no gradient). The masked autoencoder (`method="mae"`) is the control: same encoder and predictor, but the
predictor outputs the pixels of the hidden patches. `ema`, `stop_grad` and `var_weight` switch the guards against
collapse on and off.
"""

import functools

import jax
import jax.numpy as jnp
import numpy as np

SIDE, PATCH = 8, 2
GRID = SIDE // PATCH
N_PATCH = GRID * GRID


def patchify(X: np.ndarray) -> np.ndarray:
    """(n, 64) or (n, 8, 8) images to (n, 16, 4) patches, row by row."""
    x = np.asarray(X, dtype=np.float32).reshape(-1, GRID, PATCH, GRID, PATCH)
    return x.transpose(0, 1, 3, 2, 4).reshape(-1, N_PATCH, PATCH * PATCH)


def positions(d: int) -> np.ndarray:
    """Two-dimensional sinusoidal positions: half of the numbers code the row, half the column."""
    half = d // 2
    freq = 1.0 / 10 ** (2 * np.arange(half // 2) / half)
    rows, cols = np.divmod(np.arange(N_PATCH), GRID)
    enc = [np.concatenate([np.sin(p[:, None] * freq), np.cos(p[:, None] * freq)], axis=1) for p in (rows, cols)]
    return np.concatenate(enc, axis=1).astype(np.float32)


def block_masks(rng: np.random.Generator, n: int, n_target: int = 2, size: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """Multi-block masking: `n_target` square blocks of patches are the targets, every other patch is context.

    Returns indices (n, 16 - n_target * size^2) and (n, n_target * size^2). Blocks may overlap each other; a repeated
    index is replaced by a random one so that every row has the same number of context and target patches."""
    n_hidden = n_target * size * size
    context = np.empty((n, N_PATCH - n_hidden), dtype=np.int32)
    target = np.empty((n, n_hidden), dtype=np.int32)
    for i in range(n):
        hidden: set[int] = set()
        for _ in range(n_target):
            r, c = rng.integers(0, GRID - size + 1, 2)
            hidden |= {int((r + a) * GRID + c + b) for a in range(size) for b in range(size)}
        free = [p for p in rng.permutation(N_PATCH) if p not in hidden]
        while len(hidden) < n_hidden:
            hidden.add(int(free.pop()))
        target[i] = sorted(hidden)
        context[i] = [p for p in range(N_PATCH) if p not in hidden]
    return context, target


def _linear(key, n_in: int, n_out: int) -> dict:
    return {"w": jax.random.normal(key, (n_in, n_out)) / np.sqrt(n_in), "b": jnp.zeros(n_out)}


def _apply(p: dict, x):
    return x @ p["w"] + p["b"]


def _block(key, d: int) -> dict:
    k = jax.random.split(key, 6)
    return {"q": _linear(k[0], d, d), "k": _linear(k[1], d, d), "v": _linear(k[2], d, d), "o": _linear(k[3], d, d),
            "f1": _linear(k[4], d, 4 * d), "f2": _linear(k[5], 4 * d, d),
            "g1": jnp.ones(d), "c1": jnp.zeros(d), "g2": jnp.ones(d), "c2": jnp.zeros(d)}  # fmt: skip


def _norm(x, g, c, eps: float = 1e-6):
    return g * (x - x.mean(-1, keepdims=True)) / jnp.sqrt(x.var(-1, keepdims=True) + eps) + c


def _run_block(p: dict, x, heads: int):
    """Pre-norm block: x + attention(norm x), then x + feed-forward(norm x). x is (n, T, d)."""
    n, T, d = x.shape
    h = _norm(x, p["g1"], p["c1"])
    q, k, v = (_apply(p[m], h).reshape(n, T, heads, d // heads).transpose(0, 2, 1, 3) for m in "qkv")
    a = jax.nn.softmax(q @ k.transpose(0, 1, 3, 2) / np.sqrt(d // heads), axis=-1)
    x = x + _apply(p["o"], (a @ v).transpose(0, 2, 1, 3).reshape(n, T, d))
    h = _norm(x, p["g2"], p["c2"])
    return x + _apply(p["f2"], jax.nn.gelu(_apply(p["f1"], h)))


def init_params(
    seed: int = 0, d: int = 32, depth: int = 3, d_pred: int = 32, pred_depth: int = 2, out: int | None = None
) -> dict:
    """Parameters of the context encoder ("enc") and of the predictor ("pred"); `out` is the predictor's output size."""
    keys = jax.random.split(jax.random.PRNGKey(seed), depth + pred_depth + 6)
    enc = {"embed": _linear(keys[0], PATCH * PATCH, d), "blocks": [_block(k, d) for k in keys[1 : depth + 1]],
           "g": jnp.ones(d), "c": jnp.zeros(d)}  # fmt: skip
    rest = keys[depth + 1 :]
    pred = {"in": _linear(rest[0], d, d_pred), "mask": 0.02 * jax.random.normal(rest[1], (d_pred,)),
            "blocks": [_block(k, d_pred) for k in rest[2 : 2 + pred_depth]], "g": jnp.ones(d_pred),
            "c": jnp.zeros(d_pred), "out": _linear(rest[2 + pred_depth], d_pred, out or d)}  # fmt: skip
    return {"enc": enc, "pred": pred}


def encode(enc: dict, patches, index=None, heads: int = 4):
    """Tokens of the patches in `index` (all 16 when None): embed, add positions, run the blocks, norm."""
    x = _apply(enc["embed"], patches) + positions(enc["embed"]["w"].shape[1])
    if index is not None:
        x = jnp.take_along_axis(x, index[..., None], axis=1)
    for block in enc["blocks"]:
        x = _run_block(block, x, heads)
    return _norm(x, enc["g"], enc["c"])


def predict(pred: dict, context_tokens, context_index, target_index, heads: int = 4):
    """The predictor sees the context tokens plus one mask token per hidden position, and returns the hidden ones."""
    d = pred["mask"].shape[0]
    pos = jnp.asarray(positions(d))
    ctx = _apply(pred["in"], context_tokens) + pos[context_index]
    ask = pred["mask"] + pos[target_index]
    x = jnp.concatenate([ctx, ask], axis=1)
    for block in pred["blocks"]:
        x = _run_block(block, x, heads)
    x = _norm(x[:, ctx.shape[1] :], pred["g"], pred["c"])
    return _apply(pred["out"], x)


def n_params(tree) -> int:
    return int(sum(np.size(leaf) for leaf in jax.tree.leaves(tree)))


def _loss(params, target_enc, patches, ci, ti, method: str, stop_grad: bool, var_weight: float):
    z = encode(params["enc"], patches, ci)
    guess = predict(params["pred"], z, ci, ti)
    if method == "mae":
        goal = jnp.take_along_axis(patches, ti[..., None], axis=1)
        return jnp.mean((guess - goal) ** 2)
    teacher = params["enc"] if target_enc is None else target_enc
    full = encode(teacher, patches)
    goal = jnp.take_along_axis(full, ti[..., None], axis=1)
    if stop_grad:
        goal = jax.lax.stop_gradient(goal)
    loss = jnp.mean(jnp.abs(guess - goal))
    if var_weight:  # VICReg-style hinge: keep the spread of every embedding coordinate above 1
        flat = z.mean(axis=1)
        loss = loss + var_weight * jnp.mean(jax.nn.relu(1.0 - jnp.sqrt(flat.var(axis=0) + 1e-4)))
    return loss


@functools.partial(jax.jit, static_argnames=("method", "ema", "stop_grad", "var_weight"))
def _step(params, target_enc, m, v, t, patches, ci, ti, lr, decay, method, ema, stop_grad, var_weight):
    loss, grad = jax.value_and_grad(_loss)(params, target_enc if ema else None, patches, ci, ti, method, stop_grad,
                                           var_weight)  # fmt: skip
    m = jax.tree.map(lambda a, g: 0.9 * a + 0.1 * g, m, grad)
    v = jax.tree.map(lambda a, g: 0.99 * a + 0.01 * g * g, v, grad)
    scale_m, scale_v = 1 - 0.9**t, 1 - 0.99**t
    params = jax.tree.map(
        lambda p, a, b: p - lr * ((a / scale_m) / (jnp.sqrt(b / scale_v) + 1e-8) + 0.05 * p), params, m, v
    )
    target_enc = jax.tree.map(lambda a, p: decay * a + (1 - decay) * p, target_enc, params["enc"])
    return params, target_enc, m, v, loss


def embedding_stats(Z: np.ndarray) -> dict:
    """Collapse meters of (n, d) image embeddings: mean standard deviation per coordinate and effective rank
    (exponential of the entropy of the normalised covariance eigenvalues; d when all directions are used, 1 on a line)."""
    ev = np.clip(np.linalg.eigvalsh(np.cov(np.asarray(Z, dtype=np.float64).T)), 0, None)
    p = ev / max(ev.sum(), 1e-30)
    return {"std": float(np.asarray(Z).std(axis=0).mean()), "rank": float(np.exp(-(p[p > 0] * np.log(p[p > 0])).sum()))}


def embed_images(enc: dict, X: np.ndarray) -> np.ndarray:
    """One vector per image: the mean of the 16 output tokens."""
    return np.asarray(encode(enc, jnp.asarray(patchify(X))).mean(axis=1))


def train(X: np.ndarray, method: str = "jepa", epochs: int = 100, batch: int = 128, lr: float = 2e-3, d: int = 32,
          depth: int = 3, decay: float = 0.99, ema: bool = True, stop_grad: bool = True, var_weight: float = 0.0,
          seed: int = 0, probe_every: int = 0) -> dict:  # fmt: skip
    """Pretrain on unlabelled images X (n, 64) in [0, 1].

    Returns the context encoder ("enc"), the target encoder ("target"), the predictor, the loss per epoch and, every
    `probe_every` epochs, the collapse meters of the embeddings."""
    rng = np.random.default_rng(seed)
    params = init_params(seed, d=d, depth=depth, out=PATCH * PATCH if method == "mae" else d)
    target_enc = jax.tree.map(jnp.copy, params["enc"])
    m = jax.tree.map(jnp.zeros_like, params)
    v = jax.tree.map(jnp.zeros_like, params)
    patches = patchify(X)
    history: dict = {"loss": [], "meters": []}
    steps = len(X) // batch
    t = 0
    for epoch in range(epochs):
        order = rng.permutation(len(X))
        total = 0.0
        for s in range(steps):
            idx = order[s * batch : (s + 1) * batch]
            ci, ti = block_masks(rng, batch)
            t += 1
            warm = min(1.0, t / (5 * steps))
            params, target_enc, m, v, loss = _step(params, target_enc, m, v, t, patches[idx], ci, ti, lr * warm, decay,
                                                   method, ema, stop_grad, var_weight)  # fmt: skip
            total += float(loss)
        history["loss"].append(total / steps)
        if probe_every and (epoch % probe_every == 0 or epoch == epochs - 1):
            history["meters"].append({"epoch": epoch, **embedding_stats(embed_images(params["enc"], X))})
    return {"enc": params["enc"], "pred": params["pred"], "target": target_enc, **history}


def sigreg(Z: np.ndarray, n_dirs: int = 256, n_points: int = 17, seed: int = 0) -> float:
    """SIGReg statistic of (n, d) embeddings, without the factor n of the test (LeJEPA, algorithm 1, divided by n).

    Project on `n_dirs` random unit directions; for each, integrate the squared distance between the empirical
    characteristic function and exp(-t^2 / 2) of N(0, 1), with weight exp(-t^2 / 2), on [-5, 5]; average."""
    Z = np.asarray(Z, dtype=np.float64)
    A = np.random.default_rng(seed).standard_normal((Z.shape[1], n_dirs))
    A /= np.linalg.norm(A, axis=0)
    t = np.linspace(-5.0, 5.0, n_points)
    target = np.exp(-0.5 * t**2)
    ecf = np.exp(1j * (Z @ A)[:, :, None] * t).mean(axis=0)
    err = np.abs(ecf - target) ** 2 * target
    return float(np.trapezoid(err, t, axis=-1).mean())
