"""Gradient-based deep reinforcement learning for Class 13 in plain JAX: DQN (and double DQN), REINFORCE and DDPG on
the batched cart-pole and pendulum of `faa.rl`."""

import functools

import jax
import jax.numpy as jnp
import numpy as np

from faa import rl

CART_SCALE = np.array([2.4, 3.0, 0.21, 3.0])
TORQUES = np.linspace(-2.0, 2.0, 5)


def init_mlp(key, sizes) -> list:
    keys = jax.random.split(key, len(sizes) - 1)
    return [(jax.random.normal(k, (i, o)) / np.sqrt(i), jnp.zeros(o)) for k, i, o in zip(keys, sizes[:-1], sizes[1:])]


def mlp(params, x):
    for W, b in params[:-1]:
        x = jax.nn.relu(x @ W + b)
    W, b = params[-1]
    return x @ W + b


def adam_init(params):
    return (jax.tree.map(jnp.zeros_like, params), jax.tree.map(jnp.zeros_like, params), 0)


def adam(params, grad, state, lr: float):
    m, v, t = state
    t = t + 1
    m = jax.tree.map(lambda a, g: 0.9 * a + 0.1 * g, m, grad)
    v = jax.tree.map(lambda a, g: 0.999 * a + 0.001 * g * g, v, grad)
    params = jax.tree.map(
        lambda p, a, b: p - lr * (a / (1 - 0.9**t)) / (jnp.sqrt(b / (1 - 0.999**t)) + 1e-8), params, m, v
    )
    return params, (m, v, t)


class Replay:
    def __init__(self, size: int, obs: int, act: int = 1):
        self.s, self.s2 = np.zeros((size, obs), np.float32), np.zeros((size, obs), np.float32)
        self.a = np.zeros((size, act), np.float32)
        self.r, self.done = np.zeros(size, np.float32), np.zeros(size, np.float32)
        self.size, self.n = size, 0

    def add(self, s, a, r, s2, done):
        i = self.n % self.size
        self.s[i], self.a[i], self.r[i], self.s2[i], self.done[i] = s, a, r, s2, done
        self.n += 1

    def sample(self, k: int, rng):
        i = rng.integers(0, min(self.n, self.size), k)
        return self.s[i], self.a[i], self.r[i], self.s2[i], self.done[i]


class Task:
    """One agent in cart-pole (2 actions) or pendulum (5 torques, or a continuous torque)."""

    def __init__(self, name: str, rng):
        self.name, self.rng = name, rng
        self.obs, self.n_actions = (4, 2) if name == "cartpole" else (3, len(TORQUES))
        self.limit = 500 if name == "cartpole" else 200
        self.reset()

    def view(self):
        if self.name == "cartpole":
            return (self.s[0] / CART_SCALE).astype(np.float32)
        return rl.pendulum_obs(self.s)[0].astype(np.float32)

    def reset(self):
        self.s = (rl.cartpole_reset if self.name == "cartpole" else rl.pendulum_reset)(1, self.rng)
        self.t, self.total = 0, 0.0
        return self.view()

    def step(self, a):
        """`a` is an action index, or a torque (float array) for a continuous pendulum. Returns (obs, r, terminal, end)."""
        if self.name == "cartpole":
            self.s, fallen = rl.cartpole_step(self.s, np.array([a]))
            r, terminal = 1.0, bool(fallen[0])
        else:
            u = TORQUES[a] if np.ndim(a) == 0 else a[0]
            self.s, reward = rl.pendulum_step(self.s, np.array([u]))
            r, terminal = float(reward[0]), False
        self.t += 1
        self.total += r
        return self.view(), r, terminal, terminal or self.t >= self.limit


@functools.partial(jax.jit, static_argnames=("double", "gamma"))
def _dqn_update(params, target, state, batch, lr, double, gamma):
    s, a, r, s2, done = batch

    def loss(p):
        q = jnp.take_along_axis(mlp(p, s), a.astype(int), axis=1)[:, 0]
        next_target = mlp(target, s2)
        if double:
            best = jnp.argmax(mlp(p, s2), axis=1)[:, None]
            boot = jnp.take_along_axis(next_target, best, axis=1)[:, 0]
        else:
            boot = next_target.max(axis=1)
        y = r + gamma * (1 - done) * jax.lax.stop_gradient(boot)
        err = q - y
        return jnp.mean(jnp.where(jnp.abs(err) < 1, 0.5 * err**2, jnp.abs(err) - 0.5)), q.mean()

    (_, q_mean), grad = jax.value_and_grad(loss, has_aux=True)(params)
    params, state = adam(params, grad, state, lr)
    return params, state, q_mean


def dqn(task: str, steps: int = 30_000, lr: float = 1e-3, gamma: float = 0.99, replay: bool = True,
        target_every: int = 200, double: bool = False, hidden: int = 64, seed: int = 0, reward_scale: float = 0.1) -> dict:  # fmt: skip
    """DQN. `replay=False` learns from the last 64 transitions only, `target_every=1` removes the target network."""
    rng = np.random.default_rng(seed)
    env = Task(task, rng)
    params = init_mlp(jax.random.PRNGKey(seed), (env.obs, hidden, hidden, env.n_actions))
    target = params
    state = adam_init(params)
    memory = Replay(50_000 if replay else 64, env.obs)
    s = env.view()
    episodes, q_trace = [], []
    best, best_params = -np.inf, params
    act = jax.jit(mlp)
    scale = reward_scale  # 0.1 keeps the targets of order 1, inside the quadratic part of the Huber loss
    for step in range(steps):
        eps = max(0.05, 1.0 - step / (0.3 * steps))
        a = int(rng.integers(env.n_actions)) if rng.random() < eps else int(np.argmax(act(params, s)))
        s2, r, terminal, end = env.step(a)
        memory.add(s, a, r * scale, s2, terminal)
        s = s2
        if end:
            episodes.append((step, env.total))
            recent = np.mean([total for _, total in episodes[-20:]])
            if len(episodes) >= 20 and recent > best:  # checkpoint: DQN can lose a good policy again
                best, best_params = recent, params
            s = env.reset()
        if memory.n >= 500 or (not replay and memory.n >= 64):
            batch = memory.sample(64, rng)
            params, state, q_mean = _dqn_update(params, target, state, batch, lr, double, gamma)
            if step % 500 == 0:
                q_trace.append((step, float(q_mean) / scale))
        if step % target_every == 0:
            target = params
    return {"params": params, "best": best_params, "episodes": episodes, "q": q_trace}


@jax.jit
def _reinforce_update(params, state, s, a, g, lr):
    def loss(p):
        logp = jax.nn.log_softmax(mlp(p, s))
        return -jnp.mean(jnp.take_along_axis(logp, a[:, None], axis=1)[:, 0] * g)

    params, state = adam(params, jax.grad(loss)(params), state, lr)
    return params, state


def reinforce(episodes: int = 600, lr: float = 1e-2, gamma: float = 0.99, baseline: bool = True, seed: int = 0) -> dict:
    """REINFORCE on cart-pole. With `baseline` the returns of an episode are centred and divided by their std."""
    rng = np.random.default_rng(seed)
    env = Task("cartpole", rng)
    params = init_mlp(jax.random.PRNGKey(seed), (4, 32, 2))
    state = adam_init(params)
    act = jax.jit(lambda p, x: jax.nn.softmax(mlp(p, x)))
    history = []
    total_steps = 0
    for _ in range(episodes):
        s, S, A, R = env.reset(), [], [], []
        while True:
            p = np.asarray(act(params, s))
            a = int(rng.random() < p[1])
            S.append(s)
            A.append(a)
            s, r, _, end = env.step(a)
            R.append(r)
            if end:
                break
        total_steps += len(R)
        history.append((total_steps, env.total))
        G = np.zeros(len(R), np.float32)
        running = 0.0
        for t in range(len(R) - 1, -1, -1):
            running = R[t] + gamma * running
            G[t] = running
        G = (G - G.mean()) / (G.std() + 1e-6) if baseline else G
        # pad to the next power of two so that jax compiles only a few shapes; the padding has weight 0
        n = len(R)
        size = 1 << int(np.ceil(np.log2(max(n, 8))))
        Sp, Ap, Gp = np.zeros((size, 4), np.float32), np.zeros(size, np.int32), np.zeros(size, np.float32)
        Sp[:n], Ap[:n], Gp[:n] = np.array(S), A, G * size / n
        params, state = _reinforce_update(params, state, Sp, Ap, Gp, lr)
    return {"params": params, "episodes": history}


@jax.jit
def _ddpg_update(actor, critic, t_actor, t_critic, s_actor, s_critic, batch):
    s, a, r, s2, _ = batch

    def critic_loss(c):
        a2 = jnp.tanh(mlp(t_actor, s2))
        y = r + 0.99 * jax.lax.stop_gradient(mlp(t_critic, jnp.concatenate([s2, a2], axis=1))[:, 0])
        return jnp.mean((mlp(c, jnp.concatenate([s, a], axis=1))[:, 0] - y) ** 2)

    critic, s_critic = adam(critic, jax.grad(critic_loss)(critic), s_critic, 2e-3)

    def actor_loss(p):
        return -jnp.mean(mlp(critic, jnp.concatenate([s, jnp.tanh(mlp(p, s))], axis=1)))

    actor, s_actor = adam(actor, jax.grad(actor_loss)(actor), s_actor, 1e-3)
    slow = lambda t, p: jax.tree.map(lambda x, y: 0.995 * x + 0.005 * y, t, p)  # noqa: E731
    return actor, critic, slow(t_actor, actor), slow(t_critic, critic), s_actor, s_critic


def ddpg(steps: int = 15_000, noise: float = 0.1, seed: int = 0) -> dict:
    """DDPG on the pendulum: a deterministic actor (torque = 2 tanh) and a critic Q(s, a), both with slow targets."""
    rng = np.random.default_rng(seed)
    env = Task("pendulum", rng)
    ka, kc = jax.random.split(jax.random.PRNGKey(seed))
    actor, critic = init_mlp(ka, (3, 64, 64, 1)), init_mlp(kc, (4, 64, 64, 1))
    t_actor, t_critic = actor, critic
    s_actor, s_critic = adam_init(actor), adam_init(critic)
    memory = Replay(50_000, 3)
    act = jax.jit(lambda p, x: jnp.tanh(mlp(p, x)))
    s, episodes = env.view(), []
    for step in range(steps):
        if step < 1000:
            a = rng.uniform(-1, 1, 1)
        else:
            a = np.clip(np.asarray(act(actor, s)) + noise * rng.standard_normal(1), -1, 1)
        s2, r, _, end = env.step(2.0 * a)
        memory.add(s, a, 0.1 * r, s2, 0.0)
        s = s2
        if end:
            episodes.append((step, env.total))
            s = env.reset()
        if step >= 1000:
            actor, critic, t_actor, t_critic, s_actor, s_critic = _ddpg_update(
                actor, critic, t_actor, t_critic, s_actor, s_critic, memory.sample(64, rng))  # fmt: skip
    return {"actor": actor, "critic": critic, "episodes": episodes}


def evaluate(task: str, policy, episodes: int = 20, seed: int = 123) -> float:
    """Mean return of a greedy policy (`policy(obs batch) -> action index or torque batch`) over fresh starts."""
    rng = np.random.default_rng(seed)
    if task == "cartpole":
        s = rl.cartpole_reset(episodes, rng)
        alive, total = np.ones(episodes, bool), np.zeros(episodes)
        for _ in range(500):
            a = np.asarray(policy((s / CART_SCALE).astype(np.float32)))
            s2, fallen = rl.cartpole_step(s, a)
            total += alive
            alive &= ~fallen
            if not alive.any():
                break
            s = np.where(alive[:, None], s2, s)
    else:
        s, total = rl.pendulum_reset(episodes, rng), np.zeros(episodes)
        for _ in range(200):
            s, r = rl.pendulum_step(s, np.asarray(policy(rl.pendulum_obs(s).astype(np.float32))))
            total += r
    return float(total.mean())
