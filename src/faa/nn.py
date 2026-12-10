"""Minimal MLP for neuroevolution, copied from the ia-arkanoid project (agents/nn.py, itself from flappy-bird).

Agent training is neuroevolution (pyBlindOpt): `predict` runs one vector, `ravel` flattens the network into a 1D
genome and `update` loads one back. Gradient training (e.g. the brick-map autoencoder) uses the same object:
`forward`/`backward` work on batches, `Adam` and `softmax_ce` below, all numpy. A trained network keeps the genome
layout, so it runs unchanged in `predict`.
Changes vs. flappy-bird: biases are 1D (the original (n, 1) shape only worked after `update`),
`layers()` reports every hidden width, and `tanh` is available.
"""

import math

import numpy as np


class NN:
    """Fully connected feed-forward network described as a list of layer dicts.

    ARCHITECTURE = [{"input_dim": 4, "output_dim": 2, "activation": "relu"},
                    {"input_dim": 2, "output_dim": 1, "activation": "sigmoid"}]
    """

    def __init__(self, nn_architecture: list[dict], seed: int = 42, init: str = "glorot", dtype=np.float64) -> None:
        self.nn_architecture = nn_architecture
        self.params_values = init_layers(nn_architecture, seed, init)
        if (
            dtype != np.float64
        ):  # float32 halves the matmul time of gradient training; `predict` and genomes stay float64
            self.params_values = {k: v.astype(dtype) for k, v in self.params_values.items()}
        self._keys = [
            (f"W{i}", f"b{i}") for i in range(1, len(nn_architecture) + 1)
        ]  # built once: predict runs every game tick
        self._acts = [ACTIVATIONS[layer["activation"]] for layer in nn_architecture]

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Forward propagation of a 1D input vector (the per-tick hot path: no allocation beyond the matmuls)."""
        A = X if isinstance(X, np.ndarray) and X.dtype == np.float64 else np.asarray(X, dtype=np.float64)
        pv = self.params_values
        for (kw, kb), act in zip(self._keys, self._acts, strict=True):
            Z = np.dot(pv[kw], A)
            Z += pv[kb]
            A = act(Z)
        return A

    def act(self, X: np.ndarray) -> int:
        """Index of the strongest output for a 1D input; `argmax(predict(X))` without the final softmax (monotone)."""
        A = X if isinstance(X, np.ndarray) and X.dtype == np.float64 else np.asarray(X, dtype=np.float64)
        pv, last = self.params_values, len(self._keys) - 1
        for i, ((kw, kb), act) in enumerate(zip(self._keys, self._acts, strict=True)):
            Z = np.dot(pv[kw], A)
            Z += pv[kb]
            A = Z if (i == last and act is softmax) else act(Z)
        return int(A.argmax())

    def forward(self, X: np.ndarray, cache: bool = False):
        """Batch forward pass: X (B, input_dim) -> (B, output_dim); with `cache` also the trace `backward` needs."""
        A, trace = np.asarray(X), []
        for idx, layer in enumerate(self.nn_architecture, 1):
            Z = A @ self.params_values[f"W{idx}"].T + self.params_values[f"b{idx}"]
            A_new = ACTIVATIONS[layer["activation"]](Z)
            trace.append((A, Z, A_new))
            A = A_new
        return (A, trace) if cache else A

    def backward(
        self, trace: list, dout: np.ndarray, inject: dict[int, np.ndarray] | None = None
    ) -> dict[str, np.ndarray]:
        """Gradients (keys W1, b1, ...) given dLoss/dOutput of the last layer.

        Softmax layers are not supported (use `softmax_ce` on a linear last layer).
        `inject` maps a layer number (1-based) to an extra dLoss/dA for that layer's output
        (e.g. a sparsity penalty on an autoencoder's latent)."""
        grads, d = {}, dout
        for idx in range(len(self.nn_architecture), 0, -1):
            A_in, Z, A = trace[idx - 1]
            if inject and idx in inject:
                d = d + inject[idx]
            dZ = d * DERIVATIVES[self.nn_architecture[idx - 1]["activation"]](Z, A)
            grads[f"W{idx}"], grads[f"b{idx}"] = dZ.T @ A_in, dZ.sum(0)
            if idx > 1:  # the network input needs no gradient
                d = dZ @ self.params_values[f"W{idx}"]
        return grads

    def sub(self, first: int = 1, last: int | None = None) -> "NN":
        """Layers first..last (1-based, inclusive) as a new network with copied weights (e.g. an autoencoder half)."""
        last = last or len(self.nn_architecture)
        net = NN(self.nn_architecture[first - 1 : last])
        for j, idx in enumerate(range(first, last + 1), 1):
            net.params_values[f"W{j}"] = self.params_values[f"W{idx}"].copy()
            net.params_values[f"b{j}"] = self.params_values[f"b{idx}"].copy()
        return net

    def ravel(self) -> np.ndarray:
        """Flatten weights and biases (layer by layer) into one 1D vector."""
        parts = []
        for idx in range(1, len(self.nn_architecture) + 1):
            parts.append(self.params_values[f"W{idx}"].ravel())
            parts.append(self.params_values[f"b{idx}"].ravel())
        return np.concatenate(parts)

    def update(self, params: np.ndarray) -> None:
        """Load a 1D vector produced by `ravel` into the network."""
        begin = 0
        for idx in range(1, len(self.nn_architecture) + 1):
            for key in (f"W{idx}", f"b{idx}"):
                shape = self.params_values[key].shape
                size = int(np.prod(shape))
                self.params_values[key] = np.asarray(params[begin : begin + size], dtype=np.float64).reshape(shape)
                begin += size

    def layers(self) -> list[int]:
        """Number of nodes per layer (input, hidden..., output)."""
        return [self.nn_architecture[0]["input_dim"], *(layer["output_dim"] for layer in self.nn_architecture)]


def init_layers(nn_architecture: list[dict], seed: int = 42, init: str = "glorot") -> dict:
    """Zero biases; weights Glorot-uniform (default), or "he" (normal, std sqrt(2 / fan_in), for relu-like layers)."""
    rng = np.random.default_rng(seed)
    params: dict[str, np.ndarray] = {}
    for idx, layer in enumerate(nn_architecture, 1):
        nin, nout = layer["input_dim"], layer["output_dim"]
        if init == "he" and layer["activation"] in RELU_LIKE:
            params[f"W{idx}"] = rng.standard_normal((nout, nin)) * math.sqrt(2.0 / nin)
        else:
            sd = math.sqrt(6.0 / (nin + nout))
            params[f"W{idx}"] = rng.uniform(-sd, sd, (nout, nin))
        params[f"b{idx}"] = np.zeros(nout)
    return params


def network_size(nn_architecture: list[dict]) -> int:
    """Number of weights and biases (genome length)."""
    return sum(layer["output_dim"] * (layer["input_dim"] + 1) for layer in nn_architecture)


def sigmoid(Z: np.ndarray) -> np.ndarray:
    """Numerically stable logistic function."""
    return np.where(Z >= 0, 1 / (1 + np.exp(-np.abs(Z))), np.exp(-np.abs(Z)) / (1 + np.exp(-np.abs(Z))))


def relu(Z: np.ndarray) -> np.ndarray:
    return np.maximum(0, Z)


def swish(Z: np.ndarray) -> np.ndarray:
    return Z * sigmoid(Z)


def elu(Z: np.ndarray) -> np.ndarray:
    """Exponential linear unit (alpha 1); the exp argument is clipped so large positive Z cannot overflow."""
    A = np.expm1(np.minimum(Z, 0.0))  # exp(min(Z, 0)) - 1 plus max(Z, 0): one pass fewer than np.where
    A += np.maximum(Z, 0.0)
    return A


def leaky_relu(Z: np.ndarray) -> np.ndarray:
    return np.where(Z > 0, Z, 0.01 * Z)


def softmax(Z: np.ndarray) -> np.ndarray:
    """Numerically stable softmax over the last axis (a 1D vector or a batch); the 1D path is about 2x faster."""
    if Z.ndim == 1:
        e = np.exp(Z - Z.max())
        return e / e.sum()
    e = np.exp(Z - Z.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


ACTIVATIONS = {
    "softmax": softmax,
    "linear": lambda Z: Z,
    "relu": relu,
    "sigmoid": sigmoid,
    "swish": swish,
    "tanh": np.tanh,
    "elu": elu,
    "leaky_relu": leaky_relu,
}


RELU_LIKE = {"relu", "leaky_relu", "elu", "swish"}


def _d_swish(Z: np.ndarray, A: np.ndarray) -> np.ndarray:
    s = sigmoid(Z)
    return s + Z * s * (1.0 - s)


# dA/dZ per activation, from the pre-activation Z and the output A (used by `NN.backward`)
DERIVATIVES = {
    "linear": lambda Z, A: np.ones_like(Z),
    "relu": lambda Z, A: (Z > 0).astype(Z.dtype),
    "leaky_relu": lambda Z, A: np.where(Z > 0, Z.dtype.type(1), Z.dtype.type(0.01)),
    "elu": lambda Z, A: (
        np.minimum(A, 0) + 1
    ),  # A > 0 where Z > 0 (derivative 1), else A = exp(Z) - 1 (derivative exp(Z) = A + 1)
    "swish": _d_swish,
    "tanh": lambda Z, A: 1.0 - A * A,
    "sigmoid": lambda Z, A: A * (1.0 - A),
}


def softmax_ce(logits: np.ndarray, target: np.ndarray, weight: np.ndarray | None = None) -> tuple[float, np.ndarray]:
    """Weighted mean cross-entropy over cells and its gradient w.r.t. the logits (one exp pass).
    logits (B, cells, C), target (B, cells) class ids, weight (C,) per-class loss weight. Max-shifted: stable.
    The class axis is tiny (a handful of classes), where numpy's last-axis reductions are slow:
    max and sum run as a loop over
    class slices instead (3x faster for 128 x 90 x 7, same result)."""
    k = logits.shape[-1]
    m = logits[..., 0].copy()
    for j in range(1, k):
        np.maximum(m, logits[..., j], out=m)
    z = logits - m[..., None]
    zt = np.take_along_axis(z, target[..., None], -1)[..., 0]
    np.exp(z, out=z)  # now the unnormalised probabilities, reused as the gradient buffer
    s = z[..., 0].copy()
    for j in range(1, k):
        s += z[..., j]
    b, c = target.shape
    w = np.ones(target.shape, dtype=logits.dtype) if weight is None else weight.astype(logits.dtype)[target]
    norm = w.sum()
    loss = -(w * (zt - np.log(s))).sum() / norm
    r = w / (norm * s)  # gradient = (e / s - onehot) * w / norm
    for j in range(k):
        z[..., j] *= r
    z[np.arange(b)[:, None], np.arange(c)[None, :], target] -= w / norm
    return float(loss), z


class Adam:
    """Adam (Kingma & Ba 2015) with bias correction; `weight_decay` is decoupled (AdamW, Loshchilov & Hutter 2019),
    applied to weights only, never biases; optional global-norm gradient clipping.
    Updates `params` (e.g. `NN.params_values`) in place."""

    def __init__(
        self,
        params: dict,
        lr: float = 1e-3,
        betas=(0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        clip: float | None = 5.0,
    ) -> None:
        self.lr, self.b1, self.b2, self.eps, self.wd, self.clip = lr, betas[0], betas[1], eps, weight_decay, clip
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}
        self._tmp = {k: np.zeros_like(v) for k, v in params.items()}  # scratch: the update runs without allocating
        self.t = 0

    def step(self, params: dict, grads: dict, lr: float | None = None) -> float:
        """One update in place; returns the (pre-clip) global gradient norm."""
        lr = self.lr if lr is None else lr
        gn = float(np.sqrt(sum(np.vdot(g, g) for g in grads.values())))
        scale = min(1.0, self.clip / (gn + 1e-12)) if self.clip else 1.0
        self.t += 1
        c1, c2 = 1.0 - self.b1**self.t, 1.0 - self.b2**self.t
        rs2 = 1.0 / np.sqrt(c2)
        for k, p in params.items():
            g, m, v, t = grads[k], self.m[k], self.v[k], self._tmp[k]
            np.multiply(g, (1.0 - self.b1) * scale, out=t)
            m *= self.b1
            m += t  # m = b1 m + (1 - b1) g
            np.multiply(g, g, out=t)
            t *= (1.0 - self.b2) * scale * scale
            v *= self.b2
            v += t  # v = b2 v + (1 - b2) g^2
            if self.wd and k.startswith("W"):
                p *= 1.0 - lr * self.wd  # decay the pre-update weights, then the Adam step
            np.sqrt(v, out=t)
            t *= rs2
            t += self.eps  # sqrt(v_hat) + eps
            np.divide(m, t, out=t)
            t *= lr / c1
            p -= t
        return gn
