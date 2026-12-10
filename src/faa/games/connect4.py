"""Connect Four for reinforcement learning, on the rules of the `si2-connect-four` repository (`backend/rules.py`).

Seven actions (the columns) and about 4.5 x 10^12 positions: a table is out of the question, a network is not. Two
ways to see the JSON state (`{"board": 6 x 7, "player": 1 or 2}`):

* `board_features`: the whole board, mine and theirs (84 numbers), for a network with one output per column (DQN);
* `column_features`: a few numbers per COLUMN (can I win here, must I block here, would I hand a win to the opponent,
  how central is it, how many of my lines does it extend), scored by one small network with the same weights for
  every column (neuroevolution).
"""

import numpy as np

from faa.games import common
from faa.games.loader import load

R = load("si2-connect-four")
ROWS, COLS = R.ROWS, R.COLS
N_COLUMN_FEATURES = 6
N_BOARD_FEATURES = 2 * ROWS * COLS


def state_json(game, player: int) -> dict:
    return {"board": game.board.tolist(), "player": int(player)}


def board_features(state: dict) -> np.ndarray:
    """84 inputs: one plane for my discs, one for theirs."""
    b, me = np.asarray(state["board"]), state["player"]
    return np.concatenate([(b == me).ravel(), (b == 3 - me).ravel()]).astype(float)


def _lines_through(board: np.ndarray, r: int, c: int, p: int) -> int:
    """Number of the 4-windows through (r, c) that hold only discs of `p` (or are empty) and at least two of them."""
    best = 0
    for dr, dc in R.DIRECTIONS:
        for start in range(-3, 1):
            cells = [(r + (start + i) * dr, c + (start + i) * dc) for i in range(4)]
            if all(0 <= rr < ROWS and 0 <= cc < COLS for rr, cc in cells):
                vals = [board[rr, cc] for rr, cc in cells if (rr, cc) != (r, c)]
                if all(v in (0, p) for v in vals):
                    best = max(best, sum(v == p for v in vals) + 1)
    return best


def column_features(state: dict) -> np.ndarray:
    """(7, 6): per column, from the JSON state: [I win by playing it, I must block it, it hands the opponent a win on
    top, closeness to the centre, the longest line of mine it extends / 4, it is playable]."""
    board, me = np.asarray(state["board"], dtype=np.int8), state["player"]
    game = R.ConnectFour(first=me)
    game.board = board  # shared on purpose: the probes below edit it
    mine, theirs = set(game.threats(me)), set(game.threats(3 - me))
    out = np.zeros((COLS, N_COLUMN_FEATURES))
    for c in range(COLS):
        if board[0, c] != 0:
            continue
        r = int(np.flatnonzero(board[:, c] == 0)[-1])
        board[r, c] = me
        poison = 0.0
        if r > 0:
            board[r - 1, c] = 3 - me
            poison = float(game.connects(r - 1, c))
            board[r - 1, c] = 0
        extends = _lines_through(board, r, c, me) / 4
        board[r, c] = 0
        out[c] = [c in mine, c in theirs, poison, 1 - abs(c - 3) / 3, extends, 1.0]
    return out


# ---------------------------------------------------------------- policies: (game, player, rng) -> column


def random_policy(game, player, rng) -> int:
    return int(rng.choice(game.valid_actions()))


def tactical_policy(game, player, rng) -> int:
    """Win if you can, block if you must, avoid handing a win, else prefer the centre: a one-move look-ahead."""
    f = column_features(state_json(game, player))
    legal = game.valid_actions()
    score = {c: 10 * f[c, 0] + 5 * f[c, 1] - 3 * f[c, 2] + f[c, 3] + 0.3 * f[c, 4] + 0.01 * rng.random() for c in legal}
    return max(score, key=lambda c: score[c])


def column_net_policy(w: np.ndarray, sizes: tuple[int, ...]):
    """The column-scoring network as a policy: one score per playable column, the best one is played."""

    def policy(game, player, rng) -> int:
        f = column_features(state_json(game, player))
        scores = common.forward(w, f[:, : sizes[0]], sizes).ravel()
        legal = game.valid_actions()
        return legal[int(np.argmax(scores[legal]))]

    return policy


def play(first_policy, second_policy, rng) -> int:
    """One game, `first_policy` plays player 1 (red); returns the winner (0 draw)."""
    game = R.ConnectFour()
    while not game.over:
        policy = first_policy if game.turn == 1 else second_policy
        game.drop(policy(game, game.turn, rng))
    return game.winner


def match(policy, opponent, games: int = 100, seed: int = 0) -> tuple[int, int, int]:
    """(wins, draws, losses) of `policy` against `opponent`, alternating who starts."""
    rng = np.random.default_rng(seed)
    wdl = [0, 0, 0]
    for g in range(games):
        as_first = g % 2 == 0
        winner = play(policy, opponent, rng) if as_first else play(opponent, policy, rng)
        mine = 1 if as_first else 2
        wdl[0 if winner == mine else 1 if winner == 0 else 2] += 1
    return (wdl[0], wdl[1], wdl[2])


class C4Env:
    """The agent plays against `opponent` (alternating colours); `step(col)` includes the opponent's reply.

    Reward +1 win, -1 loss, `draw_reward` for a draw, 0 otherwise; an invalid column loses. The observation is the JSON
    state `{"board", "player"}`; turn it into inputs with `board_features` or `column_features`."""

    def __init__(self, opponent=tactical_policy, draw_reward: float = 0.0, seed: int = 0):
        self.opponent, self.draw_reward = opponent, draw_reward
        self.rng = np.random.default_rng(seed)
        self.games = 0

    def reset(self) -> dict:
        self.me = 1 + self.games % 2
        self.games += 1
        self.game = R.ConnectFour()
        if self.me == 2:
            self.game.drop(self.opponent(self.game, 1, self.rng))
        return state_json(self.game, self.me)

    def legal(self) -> list[int]:
        return self.game.valid_actions()

    def step(self, col: int) -> tuple[dict, float, bool]:
        if self.game.drop(col) is None:
            return state_json(self.game, self.me), -1.0, True
        if not self.game.over:
            self.game.drop(self.opponent(self.game, self.game.turn, self.rng))
        s = state_json(self.game, self.me)
        if not self.game.over:
            return s, 0.0, False
        w = self.game.winner
        return s, (self.draw_reward if w == 0 else 1.0 if w == self.me else -1.0), True


def planes(game, me: int) -> np.ndarray:
    """(6, 7, 2) planes from the point of view of `me`: my discs, their discs (input of `boardae`)."""
    b = game.board
    return np.stack([b == me, b == 3 - me], -1).astype("float32")


def latent_net_policy(w: np.ndarray, sizes: tuple[int, ...], encoder, with_columns: bool = False):
    """Policy that reads the encoded board `z` (and, if `with_columns`, the six features of each column).

    `with_columns=False`: one network `z -> 7 scores` (sizes = (latent, h, 7)).
    `with_columns=True`: one network with the same weights for every column on `[z, column features]` (sizes = (latent + 6, h, 1))."""

    def policy(game, player, rng) -> int:
        z = encoder(planes(game, player))
        if with_columns:
            f = column_features(state_json(game, player))
            scores = common.forward(w, np.hstack([np.tile(z, (COLS, 1)), f]), sizes).ravel()
        else:
            scores = common.forward(w, z, sizes).ravel()
        legal = game.valid_actions()
        return legal[int(np.argmax(scores[legal]))]

    return policy


def collect_planes(n_games: int = 400, seed: int = 0) -> np.ndarray:
    """Positions (6, 7, 2) seen by the player to move in games between mixed random and tactician players: the
    unlabelled data of the autoencoder."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_games):
        game = R.ConnectFour()
        mix = rng.random() < 0.5
        while not game.over:
            out.append(planes(game, game.turn))
            policy = tactical_policy if (mix or rng.random() < 0.5) else random_policy
            game.drop(policy(game, game.turn, rng))
    return np.array(out)


def world_policy(w: np.ndarray, sizes: tuple[int, ...], encoder, decoder, residual: bool = True):
    """JEPA-style policy: encode the board, a small evolved PREDICTOR maps the code `z` to the code of the next position
    (`z + P(z)` when `residual`), the frozen decoder turns it into a probabilistic board, and the move is the playable
    cell where that imagined board holds my disc with the highest probability. The predictor never sees the board and
    never outputs a column: it only has to know how the game advances."""

    def policy(game, player, rng) -> int:
        z = encoder(planes(game, player))
        z2 = np.clip(z + common.forward(w, z, sizes), -1, 1) if residual else np.tanh(common.forward(w, z, sizes))
        imagined = decoder(z2, logits=True)[..., 0]  # (6, 7) log-odds that my disc is there (no ties among near-zero probabilities)
        legal = game.valid_actions()
        rows = [int(np.flatnonzero(game.board[:, c] == 0)[-1]) for c in legal]
        return legal[int(np.argmax([imagined[r, c] for r, c in zip(rows, legal)]))]

    return policy


def collect_world(n_games: int = 400, seed: int = 0) -> np.ndarray:
    """Boards (mover's view) BEFORE and AFTER each move of games between the tactician and a random player: the
    unlabelled data of the encoder-decoder, so that its decoder knows what good next positions look like."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_games):
        game = R.ConnectFour()
        mix = rng.random() < 0.7
        while not game.over:
            me = game.turn
            out.append(planes(game, me))
            game.drop((tactical_policy if (mix or rng.random() < 0.5) else random_policy)(game, me, rng))
            out.append(planes(game, me))
    return np.array(out)


def expert_positions(n_games: int = 150, seed: int = 0):
    """Positions of mixed games with the tactician's column: the bootstrap data of session 1 (`Imitation`)."""
    rng = np.random.default_rng(seed)
    games, moves = [], []
    for _ in range(n_games):
        game = R.ConnectFour()
        while not game.over:
            me = game.turn
            best = tactical_policy(game, me, rng)
            games.append((game.board.copy(), me))
            moves.append(best)
            game.drop(best if rng.random() < 0.6 else random_policy(game, me, rng))
    return games, np.array(moves)


class Imitation:
    """Session 1, a graded fitness: cross-entropy of the policy's softmax over the playable columns against the tactician's
    column. Every network gets a different score from generation 0, so evolution has a slope to follow (MINIMISED).
    `scorer(w, board, me) -> 7 scores`; the games of session 2 then start from this population."""

    def __init__(self, scorer, positions, moves):
        self.scorer, self.positions, self.moves = scorer, positions, moves

    def __call__(self, w) -> float:
        total = 0.0
        for (board, me), m in zip(self.positions, self.moves):
            s = np.asarray(self.scorer(np.asarray(w), board, me), dtype=float)
            legal = board[0] == 0
            s = np.where(legal, s, -1e9)
            s = s - s.max()
            total -= s[m] - np.log(np.exp(s[legal]).sum())
        return total / len(self.moves)


class WorldScorer:
    """Seven scores from the imagined board: `scorer(w, board, me)`."""

    def __init__(self, sizes, encoder, decoder, residual: bool = True):
        self.sizes, self.encoder, self.decoder, self.residual = sizes, encoder, decoder, residual

    def __call__(self, w, board, me):
        z = self.encoder(np.stack([board == me, board == 3 - me], -1).astype("float32"))
        out = common.forward(w, z, self.sizes)
        z2 = np.clip(z + out, -1, 1) if self.residual else np.tanh(out)
        imagined = self.decoder(z2, logits=True)[..., 0]
        rows = [int(np.flatnonzero(board[:, c] == 0)[-1]) if board[0, c] == 0 else 0 for c in range(COLS)]
        return np.array([imagined[r, c] for r, c in zip(rows, range(COLS))])
