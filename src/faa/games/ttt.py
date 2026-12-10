"""Tic-tac-toe for reinforcement learning, on the rules of the `tictactoe-rl` repository (`src/rules.py`).

Three kinds of things live here:

* an exact solver (negamax over the 5,478 reachable positions): the value of a position and its optimal moves, used
  as the perfect agent, as the label of a "which move is right" puzzle and as an exact judge of any policy;
* a single-agent environment (`TTTEnv`) in which the opponent is part of the world, for tabular and deep RL;
* a feature vector computed from the JSON state of the game (`features`), the only thing a network ever sees.

A policy is a function `policy(cells, player, rng) -> cell` (cells: 9 numbers, 0 empty, 1 X, 2 O).
"""

from functools import lru_cache

import numpy as np

from faa.games import common
from faa.games.loader import load

R = load("tictactoe-rl")
LINES = R.LINES
N_FEATURES = 18


def state_json(cells, player: int) -> dict:
    """What the aigf server sends an agent (`board` as 9 cells and `player`): the world state as JSON."""
    return {"board": [int(c) for c in cells], "player": int(player)}


def features(state: dict) -> np.ndarray:
    """18 inputs from the JSON state: one indicator per cell for "mine" and one for "theirs"."""
    cells, me = np.asarray(state["board"]), state["player"]
    return np.concatenate([(cells == me), (cells == 3 - me)]).astype(float)


N_CELL_FEATURES = 11


def cell_features(state: dict) -> np.ndarray:
    """(9, 11): the same JSON state described cell by cell, so that ONE small network scores all nine cells with the
    same weights: [empty, I complete a line here, they would complete one here, I create two threats here (a fork),
    they would create a fork here, centre, corner, open lines of mine through it, open lines of theirs through it,
    corner opposite to one of theirs, a threat of mine here that forces a harmless reply]."""
    cells, me = np.asarray(state["board"]), state["player"]
    game = R.TicTacToe.from_cells(cells, me)
    out = np.zeros((9, N_CELL_FEATURES))
    for i in range(9):
        if cells[i]:
            continue
        mine_i = [line for line in LINES if i in line]
        out[i, 0] = 1
        for who, col, fork_col in ((me, 1, 3), (3 - me, 2, 4)):
            trial = R.TicTacToe.from_cells(cells, who)
            trial.cells[i] = who
            out[i, col] = float(R.line_winner(trial.cells) == who)
            out[i, fork_col] = float(len(trial.winning_moves(who)) >= 2 and not out[i, col])
        out[i, 5] = float(i == 4)
        out[i, 6] = float(i in (0, 2, 6, 8))
        out[i, 7] = sum(1 for line in mine_i if all(cells[j] in (0, me) for j in line)) / 4
        out[i, 8] = sum(1 for line in mine_i if all(cells[j] in (0, 3 - me) for j in line)) / 4
        out[i, 9] = float(i in (0, 2, 6, 8) and cells[8 - i] == 3 - me)
        mine = R.TicTacToe.from_cells(cells, me)
        mine.cells[i] = me
        threats = mine.winning_moves(me)
        if threats and not out[i, 1]:
            reply = R.TicTacToe.from_cells(mine.cells, 3 - me)
            reply.cells[threats[0]] = 3 - me
            out[i, 10] = float(R.line_winner(reply.cells) == 0 and len(reply.winning_moves(3 - me)) < 2)
    return out


# ---------------------------------------------------------------- exact solver


@lru_cache(maxsize=None)
def solve(cells: tuple, player: int) -> tuple[int, tuple]:
    """(value for `player` to move: +1 win, 0 draw, -1 loss; the moves that achieve it). Perfect play on both sides."""
    if R.line_winner(cells):
        return -1, ()  # the previous player completed a line
    empty = [i for i in range(9) if cells[i] == 0]
    if not empty:
        return 0, ()
    values = {}
    for i in empty:
        nxt = cells[:i] + (player,) + cells[i + 1 :]
        values[i] = -solve(nxt, 3 - player)[0]
    best = max(values.values())
    return best, tuple(i for i in empty if values[i] == best)


def reachable() -> list[tuple[tuple, int]]:
    """Every (cells, player to move) of a game that is not over, X moves first."""
    seen, stack, out = set(), [((0,) * 9, 1)], []
    while stack:
        cells, p = stack.pop()
        if (cells, p) in seen or R.line_winner(cells) or all(cells):
            continue
        seen.add((cells, p))
        out.append((cells, p))
        stack += [(cells[:i] + (p,) + cells[i + 1 :], 3 - p) for i in range(9) if cells[i] == 0]
    return out


# ---------------------------------------------------------------- policies


def random_policy(cells, player, rng) -> int:
    return int(rng.choice([i for i in range(9) if cells[i] == 0]))


def perfect_policy(cells, player, rng) -> int:
    """The perfect agent: a random one among the optimal moves (it never loses, and it varies its play)."""
    return int(rng.choice(solve(tuple(int(c) for c in cells), player)[1]))


def noisy_perfect(eps: float):
    """Perfect play, except that with probability `eps` it plays a random move: a beatable teacher."""

    def policy(cells, player, rng) -> int:
        return random_policy(cells, player, rng) if rng.random() < eps else perfect_policy(cells, player, rng)

    return policy


def tactical_policy(cells, player, rng) -> int:
    """Win if you can, block if you must, else random: the baseline of a one-move look-ahead."""
    game = R.TicTacToe.from_cells(cells, player)
    for who in (player, 3 - player):
        wins = game.winning_moves(who)
        if wins:
            return int(rng.choice(wins))
    return random_policy(cells, player, rng)


def net_policy(w: np.ndarray, sizes: tuple[int, ...]):
    """A deterministic policy: the legal cell with the highest output of the network."""

    def policy(cells, player, rng) -> int:
        out = common.forward(w, features(state_json(cells, player)), sizes)
        legal = [i for i in range(9) if cells[i] == 0]
        return legal[int(np.argmax(out[legal]))]

    return policy


@lru_cache(maxsize=None)
def cached_cell_features(cells: tuple, player: int) -> np.ndarray:
    """`cell_features` of a position, remembered: at most 4,520 positions exist, and a fitness asks for the same ones
    over and over (the array is shared: do not write to it)."""
    return cell_features(state_json(cells, player))


def cell_net_policy(w: np.ndarray, sizes: tuple[int, ...]):
    """The cell-scoring network (`sizes = (11, h, 1)`) as a policy: the legal cell with the highest score."""

    def policy(cells, player, rng) -> int:
        scores = common.forward(w, cached_cell_features(tuple(int(c) for c in cells), player), sizes).ravel()
        legal = [i for i in range(9) if cells[i] == 0]
        return legal[int(np.argmax(scores[legal]))]

    return policy


def play(policy_x, policy_o, rng, cells=None, first: int = 1) -> int:
    """One game from `cells` (empty by default) with `first` to move; returns the winner (0 draw)."""
    game = R.TicTacToe.from_cells(cells if cells is not None else [0] * 9, first)
    while not game.over:
        policy = policy_x if game.turn == 1 else policy_o
        game.play(policy(game.cells, game.turn, rng))
    return game.winner


def match(policy, opponent, games: int = 200, seed: int = 0) -> tuple[int, int, int]:
    """(wins, draws, losses) of `policy` against `opponent`, half of the games as X and half as O."""
    rng = np.random.default_rng(seed)
    wdl = [0, 0, 0]
    for g in range(games):
        as_x = g % 2 == 0
        winner = play(policy, opponent, rng) if as_x else play(opponent, policy, rng)
        mine = 1 if as_x else 2
        wdl[0 if winner == mine else 1 if winner == 0 else 2] += 1
    return (wdl[0], wdl[1], wdl[2])


# ---------------------------------------------------------------- exact judge


def outcomes(policy, me: int, opponent: str = "optimal") -> tuple[int, int, int]:
    """Leaves of the game tree (wins, draws, losses) when `policy` plays `me` and the opponent tries EVERY move
    (`opponent="any"`) or every optimal move (`"optimal"`: the perfect agent with all its tie-breaks).
    `policy` must be deterministic; positions are memoised, so this costs one forward pass per position."""
    rng = np.random.default_rng(0)
    memo: dict = {}

    def walk(cells: tuple, turn: int) -> tuple[int, int, int]:
        key = (cells, turn)
        if key in memo:
            return memo[key]
        w = R.line_winner(cells)
        if w or all(cells):
            res = (int(w == me), int(w == 0), int(w == 3 - me))
        elif turn == me:
            i = policy(cells, turn, rng)
            res = walk(cells[:i] + (turn,) + cells[i + 1 :], 3 - turn)
        else:
            moves = solve(cells, turn)[1] if opponent == "optimal" else [i for i in range(9) if cells[i] == 0]
            tot = tuple(map(sum, zip(*[walk(cells[:i] + (turn,) + cells[i + 1 :], 3 - turn) for i in moves])))
            res = (tot[0], tot[1], tot[2])
        memo[key] = res
        return res

    return walk((0,) * 9, 1)


def judge(policy, opponent: str = "optimal") -> dict:
    """Exact outcomes of a deterministic policy as X and as O: leaves won/drawn/lost and the share lost."""
    res = {}
    for name, me in (("X", 1), ("O", 2)):
        w, d, l = outcomes(policy, me, opponent)
        res[name] = {"win": w, "draw": d, "loss": l, "loss_share": l / (w + d + l)}
    return res


# ---------------------------------------------------------------- single-agent environment


class TTTEnv:
    """The agent plays X or O (alternating) against `opponent`; the opponent's replies are part of the transition.

    `step(a)` returns (cells seen by the agent, reward, done) with reward +1 win, 0 draw, -1 loss (`draw_reward`
    changes the middle value) and 0 on every move before the end. An illegal move loses at once (reward -1)."""

    def __init__(self, opponent=random_policy, draw_reward: float = 0.0, seed: int = 0):
        self.opponent, self.draw_reward = opponent, draw_reward
        self.rng = np.random.default_rng(seed)
        self.games = 0

    def reset(self) -> tuple:
        self.me = 1 + self.games % 2
        self.games += 1
        self.game = R.TicTacToe.from_cells([0] * 9, 1)
        if self.me == 2:
            self.game.play(self.opponent(self.game.cells, 1, self.rng))
        return self.view()

    def view(self) -> tuple:
        """Cells from the agent's point of view: +1 mine, -1 theirs (a hashable state for tables)."""
        return tuple(int(0 if c == 0 else 1 if c == self.me else -1) for c in self.game.cells)

    def legal(self) -> list[int]:
        return self.game.valid_actions()

    def step(self, a: int) -> tuple[tuple, float, bool]:
        if not self.game.play(a):
            return self.view(), -1.0, True
        if not self.game.over:
            self.game.play(self.opponent(self.game.cells, self.game.turn, self.rng))
        if not self.game.over:
            return self.view(), 0.0, False
        w = self.game.winner
        return self.view(), (self.draw_reward if w == 0 else 1.0 if w == self.me else -1.0), True


# ---------------------------------------------------------------- tabular learning


def view_of(cells, player: int) -> tuple:
    """Cells from `player`'s point of view (+1 mine, -1 theirs): the table key."""
    return tuple(int(0 if c == 0 else 1 if c == player else -1) for c in cells)


def table_policy(Q: dict, eps: float = 0.0):
    """Greedy (or epsilon-greedy) policy of a Q table (dict: view -> 9 values); unseen states play at random."""

    def policy(cells, player, rng) -> int:
        legal = [i for i in range(9) if cells[i] == 0]
        if rng.random() < eps or view_of(cells, player) not in Q:
            return int(rng.choice(legal))
        q = Q[view_of(cells, player)]
        best = max(q[i] for i in legal)
        return int(rng.choice([i for i in legal if q[i] == best]))

    return policy


def q_learn(opponent, episodes: int = 20_000, alpha: float = 0.3, eps: float = 0.2, gamma: float = 1.0,
            draw_reward: float = 0.0, seed: int = 0, eval_every: int = 1000, eval_games: int = 100,
            eval_against=(random_policy, tactical_policy)) -> dict:  # fmt: skip
    """Tabular Q-learning of a tic-tac-toe player against `opponent` (a policy; pass `None` for self-play, where the
    opponent is the table being learnt). Returns the table and the evaluation curve: every `eval_every` episodes the
    greedy table plays `eval_games` games against each policy of `eval_against` and against the perfect agent
    (columns: episode, then wins, draws, losses per opponent)."""
    rng = np.random.default_rng(seed)
    Q: dict = {}

    def q_of(s):
        return Q.setdefault(s, np.zeros(9))

    own = table_policy(Q, eps)
    env = TTTEnv(own if opponent is None else opponent, draw_reward, seed)
    curve = []
    for ep in range(1, episodes + 1):
        s, done = env.reset(), False
        while not done:
            legal = env.legal()
            q = q_of(s)
            if rng.random() < eps:
                a = int(rng.choice(legal))
            else:
                best = max(q[i] for i in legal)
                a = int(rng.choice([i for i in legal if q[i] == best]))
            s2, r, done = env.step(a)
            target = r if done else r + gamma * max(q_of(s2)[i] for i in env.legal())
            q[a] += alpha * (target - q[a])
            s = s2
        if ep % eval_every == 0:
            greedy = table_policy(Q)
            row = [ep]
            for opp in (*eval_against, perfect_policy):
                row += list(match(greedy, opp, eval_games, seed=ep))
            curve.append(row)
    return {"Q": Q, "curve": np.array(curve), "states": len(Q)}
