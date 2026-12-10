"""Pieces shared by the game environments: a small MLP (`faa.nn.NN`, from the Arkanoid agents) on a flat weight vector, a frame stack and a rollout helper."""

from collections import deque
from typing import cast

import numpy as np

from faa.nn import NN


def n_weights(sizes: tuple[int, ...]) -> int:
    """Weights and biases of an MLP with these layer sizes."""
    return sum((i + 1) * o for i, o in zip(sizes[:-1], sizes[1:]))


ACT = "tanh"  # hidden activation of `forward`: any of `faa.nn.ACTIVATIONS` (tanh, relu, leaky_relu, swish, ...)
_NETS: dict = {}


def set_activation(name: str) -> None:
    global ACT
    ACT = name


def architecture(sizes: tuple[int, ...], act: str | None = None) -> list[dict]:
    """Layer dicts of `faa.nn.NN` for these sizes: hidden layers with `act` (default `ACT`), a linear output."""
    act = act or ACT
    last = len(sizes) - 2
    return [{"input_dim": i, "output_dim": o, "activation": "linear" if k == last else act} for k, (i, o) in enumerate(zip(sizes[:-1], sizes[1:]))]


def forward(w: np.ndarray, x: np.ndarray, sizes: tuple[int, ...]) -> np.ndarray:
    """The network of `faa.nn.NN` with the genome `w` (its `ravel` layout: W1, b1, W2, b2, ...). `x` is (inputs,) or
    (batch, inputs); a batch is how one network with shared weights scores every cell or column."""
    key = (tuple(sizes), ACT)
    net = _NETS.get(key)
    if net is None:
        net = _NETS[key] = NN(architecture(sizes))
    net.update(w)
    x = np.asarray(x, dtype=np.float64)
    return cast(np.ndarray, net.predict(x) if x.ndim == 1 else net.forward(x))


class FrameStack:
    """The last `k` feature vectors of an episode, concatenated (oldest first). At the start the first one repeats,
    so the stack never has holes. `k = 1` is the plain observation."""

    def __init__(self, k: int = 1):
        self.k = k
        self.frames: deque[np.ndarray] = deque(maxlen=k)

    def reset(self, x: np.ndarray) -> np.ndarray:
        self.frames.clear()
        for _ in range(self.k):
            self.frames.append(np.asarray(x, dtype=float))
        return self.stacked()

    def push(self, x: np.ndarray) -> np.ndarray:
        self.frames.append(np.asarray(x, dtype=float))
        return self.stacked()

    def stacked(self) -> np.ndarray:
        return np.concatenate(self.frames)
