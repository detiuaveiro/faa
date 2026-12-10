"""A convolutional autoencoder for board games, and its encoder as plain NumPy (fast inside a fitness function).

The board is a stack of planes `(H, W, C)` (mine, theirs, ...). The encoder is Conv(3x3) - Conv(3x3) - Dense to a
latent vector `z` of a few numbers; the decoder mirrors it. Keras trains it (reconstruction, an unlabelled task);
`NumpyEncoder` copies the weights, so that neuroevolution can call it millions of times without a deep-learning
framework in each worker. The evolved policy then reads `z` only: it never sees the board."""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def build(shape: tuple[int, int, int], latent: int = 8, filters: tuple[int, int] = (8, 12), target_channels: int | None = None):
    """Keras autoencoder `(H, W, C) -> z -> (H, W, target_channels or C)`; returns (autoencoder, encoder)."""
    import keras
    from keras import layers

    h, w, c = shape
    x = inp = keras.Input(shape)
    x = layers.Conv2D(filters[0], 3, activation="leaky_relu")(x)
    x = layers.Conv2D(filters[1], 3, activation="leaky_relu")(x)
    flat = layers.Flatten()(x)
    z = layers.Dense(latent, activation="tanh", name="z")(flat)
    d = layers.Dense((h - 4) * (w - 4) * filters[1], activation="leaky_relu")(z)
    d = layers.Reshape((h - 4, w - 4, filters[1]))(d)
    d = layers.Conv2DTranspose(filters[0], 3, activation="leaky_relu")(d)
    out = layers.Conv2DTranspose(target_channels or c, 3, activation="sigmoid")(d)
    ae = keras.Model(inp, out)
    ae.compile(optimizer=keras.optimizers.Adam(2e-3), loss="binary_crossentropy")
    return ae, keras.Model(inp, z)


class NumpyEncoder:
    """The trained encoder without Keras: `encoder(planes)` with planes `(H, W, C)` or `(N, H, W, C)` returns z."""

    def __init__(self, encoder):
        ws = [np.asarray(w) for w in encoder.get_weights()]
        (self.k1, self.b1, self.k2, self.b2, self.wz, self.bz) = ws
        self.latent = self.wz.shape[1]

    @staticmethod
    def _conv(x, k, b):
        win = sliding_window_view(x, k.shape[:2], axis=(1, 2))  # (N, H', W', C, kh, kw)
        y = np.einsum("nhwcij,ijco->nhwo", win, k) + b
        return np.where(y > 0, y, 0.2 * y)  # leaky ReLU, as in Keras

    def __call__(self, planes):
        x = np.asarray(planes, dtype=np.float32)
        single = x.ndim == 3
        x = x[None] if single else x
        z = np.tanh(self._conv(self._conv(x, self.k1, self.b1), self.k2, self.b2).reshape(len(x), -1) @ self.wz + self.bz)
        return z[0] if single else z


def train(ae, planes: np.ndarray, targets: np.ndarray | None = None, epochs: int = 40, seed: int = 0) -> list[float]:
    """Fit the autoencoder (targets default to the input: reconstruction); returns the loss per epoch."""
    import keras

    keras.utils.set_random_seed(seed)
    hist = ae.fit(planes, planes if targets is None else targets, epochs=epochs, batch_size=64, verbose=0, shuffle=True)
    return [float(v) for v in hist.history["loss"]]


def build_predictor(shape: tuple[int, int, int], latent: int = 16, n_out: int = 100, filters: tuple[int, int] = (8, 12)):
    """Encoder plus a linear-sigmoid head that decodes `z` to `n_out` numbers (for Battleship: the probability that a
    ship covers each cell, an unseen quantity). Same encoder as `build`, so `NumpyEncoder` reads it; returns
    (model, encoder)."""
    import keras
    from keras import layers

    x = inp = keras.Input(shape)
    x = layers.Conv2D(filters[0], 3, activation="leaky_relu")(x)
    x = layers.Conv2D(filters[1], 3, activation="leaky_relu")(x)
    z = layers.Dense(latent, activation="tanh", name="z")(layers.Flatten()(x))
    out = layers.Dense(n_out, activation="sigmoid", name="head")(z)
    model = keras.Model(inp, out)
    model.compile(optimizer=keras.optimizers.Adam(2e-3), loss="binary_crossentropy")
    return model, keras.Model(inp, z), model.get_layer("head")


def head_numpy(head_layer):
    """`z -> sigmoid(z W + b)` of the head of `build_predictor`, in NumPy."""
    w, b = (np.asarray(v) for v in head_layer.get_weights())
    return lambda z: 1.0 / (1.0 + np.exp(-(z @ w + b)))


def build_world(shape: tuple[int, int, int], latent: int = 16, filters: tuple[int, int] = (8, 12), hidden: int = 64):
    """Encoder-decoder of a board, the two frozen halves of a JEPA-style agent: conv encoder to `z`, dense decoder from
    `z` back to the board planes (probabilities). Returns (autoencoder, encoder, decoder-layers)."""
    import keras
    from keras import layers

    h, w, c = shape
    x = inp = keras.Input(shape)
    x = layers.Conv2D(filters[0], 3, activation="leaky_relu")(x)
    x = layers.Conv2D(filters[1], 3, activation="leaky_relu")(x)
    z = layers.Dense(latent, activation="tanh", name="z")(layers.Flatten()(x))
    d1 = layers.Dense(hidden, activation="leaky_relu", name="dec1")
    d2 = layers.Dense(h * w * c, activation="sigmoid", name="dec2")
    out = layers.Reshape(shape)(d2(d1(z)))
    ae = keras.Model(inp, out)
    ae.compile(optimizer=keras.optimizers.Adam(2e-3), loss="binary_crossentropy")
    return ae, keras.Model(inp, z), (d1, d2)


class NumpyDecoder:
    """`z -> board probabilities (H, W, C)` of the dense decoder of `build_world`, in NumPy."""

    def __init__(self, decoder_layers, shape):
        (self.w1, self.b1), (self.w2, self.b2) = ([np.asarray(v) for v in l.get_weights()] for l in decoder_layers)
        self.shape = shape

    def __call__(self, z, logits: bool = False):
        h = z @ self.w1 + self.b1
        h = np.where(h > 0, h, 0.2 * h)
        a = h @ self.w2 + self.b2
        return (a if logits else 1.0 / (1.0 + np.exp(-a))).reshape(*z.shape[:-1], *self.shape)
