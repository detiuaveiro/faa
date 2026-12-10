"""Deep reinforcement learning in Keras 3 for the game environments of Class 13: DQN (replay buffer, target network,
optional double Q) and REINFORCE (with a baseline) on small MLPs.

Keras 3 runs on JAX here (`KERAS_BACKEND=jax`), and the same code runs on TensorFlow or PyTorch: nothing below calls
a backend. The networks have a few thousand weights, so a CPU is faster than any accelerator (the transfer of a
batch of 64 states costs more than the arithmetic); an NPU only runs finished models, it does not train them.

An environment is any object with `reset() -> obs` and `step(a) -> (obs, reward, done)` returning flat vectors;
`legal()` (optional) returns the playable actions and masks both the greedy choice and the targets.
"""

import os

os.environ.setdefault("KERAS_BACKEND", "jax")

import keras
import numpy as np


def mlp(n_in: int, n_out: int, hidden: tuple[int, ...] = (32, 32), lr: float = 1e-3, loss: str = "huber"):
    """A small MLP compiled for regression (`loss="huber"`) or for a softmax policy (`loss="policy"`)."""
    layers = [keras.layers.Input((n_in,))] + [keras.layers.Dense(h, activation="relu") for h in hidden]
    layers.append(keras.layers.Dense(n_out, activation="softmax" if loss == "policy" else None))
    net = keras.Sequential(layers)
    net.compile(
        optimizer=keras.optimizers.Adam(lr),
        loss=keras.losses.SparseCategoricalCrossentropy() if loss == "policy" else keras.losses.Huber(),
    )
    return net


def q_values(net, obs: np.ndarray) -> np.ndarray:
    return net.predict_on_batch(obs[None].astype("float32"))[0]


def _mask(q: np.ndarray, legal) -> np.ndarray:
    if legal is None:
        return q
    out = np.full_like(q, -np.inf)
    out[legal] = q[legal]
    return out


class Replay:
    """Ring buffer of transitions (s, a, r, s', done, legal mask of s')."""

    def __init__(self, size: int, n_obs: int, n_actions: int):
        self.s = np.zeros((size, n_obs), "float32")
        self.s2 = np.zeros((size, n_obs), "float32")
        self.a = np.zeros(size, int)
        self.r = np.zeros(size, "float32")
        self.d = np.zeros(size, "float32")
        self.m = np.ones((size, n_actions), bool)
        self.size, self.n = size, 0

    def add(self, s, a, r, s2, d, m=None):
        i = self.n % self.size
        self.s[i], self.a[i], self.r[i], self.s2[i], self.d[i] = s, a, r, s2, d
        self.m[i] = True if m is None else m
        self.n += 1

    def sample(self, k: int, rng):
        idx = rng.integers(0, min(self.n, self.size), k)
        return self.s[idx], self.a[idx], self.r[idx], self.s2[idx], self.d[idx], self.m[idx]


def dqn(env, n_obs: int, n_actions: int, *, steps: int = 20_000, hidden: tuple[int, ...] = (32, 32), lr: float = 1e-3,
        gamma: float = 0.99, batch: int = 64, buffer: int = 20_000, warmup: int = 500, train_every: int = 2,
        target_every: int | None = 250, replay: bool = True, double: bool = False, eps: tuple = (1.0, 0.05, 0.4),
        seed: int = 0, evaluate=None, eval_every: int = 2_500) -> dict:  # fmt: skip
    """DQN. `target_every=None` bootstraps from the online network (no target network); `replay=False` learns from the
    last transition only (batch of one, in order). `eps` = (start, end, fraction of the steps of the decay).
    `evaluate(net)` (optional; a number or a tuple) is called every `eval_every` steps for the learning curve.
    Returns the network and the histories: episode returns, losses, mean max-Q, evaluations."""
    keras.utils.set_random_seed(seed)
    rng = np.random.default_rng(seed)
    net = mlp(n_obs, n_actions, hidden, lr)
    target = mlp(n_obs, n_actions, hidden, lr)
    target.set_weights(net.get_weights())
    buf = Replay(buffer, n_obs, n_actions)
    hist: dict = {"episode_return": [], "episode_end": [], "loss": [], "q": [], "eval": []}
    obs, total = env.reset(), 0.0

    def legal_of(e):
        return e.legal() if hasattr(e, "legal") else None

    for t in range(1, steps + 1):
        e = max(eps[1], eps[0] - (eps[0] - eps[1]) * t / (eps[2] * steps))
        legal = legal_of(env)
        q = q_values(net, obs)
        a = int(rng.choice(legal if legal is not None else n_actions)) if rng.random() < e else int(np.argmax(_mask(q, legal)))
        nxt, r, done = env.step(a)
        total += r
        mask = np.zeros(n_actions, bool)
        nl = None if done else legal_of(env)
        mask[:] = True if nl is None else False
        if nl is not None:
            mask[nl] = True
        buf.add(obs, a, r, nxt, float(done), mask)
        obs = nxt
        if done:
            hist["episode_return"].append(total)
            hist["episode_end"].append(t)
            obs, total = env.reset(), 0.0
        if t >= warmup and t % train_every == 0:
            if replay:
                s, ac, rw, s2, d, m = buf.sample(batch, rng)
            else:  # the most recent transition only: correlated, one sample at a time
                i = (buf.n - 1) % buf.size
                s, ac, rw, s2, d, m = buf.s[i : i + 1], buf.a[i : i + 1], buf.r[i : i + 1], buf.s2[i : i + 1], buf.d[i : i + 1], buf.m[i : i + 1]
            boot_net = target if target_every else net
            q2 = boot_net.predict_on_batch(s2)
            if double:
                pick = np.argmax(np.where(m, net.predict_on_batch(s2), -np.inf), axis=1)
                nxt_v = q2[np.arange(len(pick)), pick]
            else:
                nxt_v = np.max(np.where(m, q2, -np.inf), axis=1)
            nxt_v = np.where(np.isfinite(nxt_v), nxt_v, 0.0)
            y = np.array(net.predict_on_batch(s))
            y[np.arange(len(ac)), ac] = rw + gamma * (1 - d) * nxt_v
            hist["loss"].append(float(net.train_on_batch(s, y)))
            hist["q"].append(float(np.max(y)))
        if target_every and t % target_every == 0:
            target.set_weights(net.get_weights())
        if evaluate and t % eval_every == 0:
            hist["eval"].append((t, evaluate(net)))
    hist["net"] = net
    return hist


def greedy(net, legal_fn=None):
    """Policy from a Q network: `act(obs, legal=None) -> action`."""

    def act(obs, legal=None):
        return int(np.argmax(_mask(q_values(net, obs), legal)))

    return act


def reinforce(env, n_obs: int, n_actions: int, *, episodes: int = 400, hidden: tuple[int, ...] = (32,), lr: float = 3e-3,
              gamma: float = 0.99, baseline: bool = True, seed: int = 0, max_steps: int = 1000, evaluate=None,
              eval_every: int = 50) -> dict:  # fmt: skip
    """REINFORCE with a softmax policy. The update is a supervised step: cross-entropy of the action taken, weighted by
    the return G_t (minus a running mean baseline): minimising -G log pi(a|s) is the policy gradient."""
    keras.utils.set_random_seed(seed)
    rng = np.random.default_rng(seed)
    net = mlp(n_obs, n_actions, hidden, lr, loss="policy")
    hist: dict = {"episode_return": [], "eval": []}
    base = 0.0
    for ep in range(1, episodes + 1):
        obs, S, A, R = env.reset(), [], [], []
        for _ in range(max_steps):
            p = net.predict_on_batch(obs[None].astype("float32"))[0].astype(float)
            legal = env.legal() if hasattr(env, "legal") else None
            if legal is not None:
                q = np.zeros_like(p)
                q[legal] = p[legal]
                p = q
            p = p / p.sum()
            a = int(rng.choice(n_actions, p=p))
            S.append(obs)
            A.append(a)
            obs, r, done = env.step(a)
            R.append(r)
            if done:
                break
        G, g = np.zeros(len(R)), 0.0
        for i in reversed(range(len(R))):
            g = R[i] + gamma * g
            G[i] = g
        hist["episode_return"].append(float(sum(R)))
        adv = G - (base if baseline else 0.0)
        if baseline:
            base = 0.9 * base + 0.1 * G.mean() if ep > 1 else G.mean()
            adv = adv / (adv.std() + 1e-8)
        net.train_on_batch(np.array(S, "float32"), np.array(A), sample_weight=adv.astype("float32"))
        if evaluate and ep % eval_every == 0:
            hist["eval"].append((ep, float(evaluate(net))))
    hist["net"] = net
    return hist
