"""Viewers for the class demos, inside the notebook (no server, no browser tab).

* `TTTModel` and `TTTMatch`: play tic-tac-toe against a trained model and see its decision BEFORE it moves: the score
  the model gives to every free cell and the cell it would pick. `play_widget` is the clickable board (ipywidgets);
  the match logic itself is plain Python (`TTTMatch.human`, `TTTMatch.preview`, `TTTMatch.model_move`).
* `flappy_live`: train a population of Flappy Bird networks and WATCH every generation fly: all birds in the same
  pipes at once, dead birds fade, the best one is drawn on top. `flappy_replay` flies one network.

Both use the rules modules of the game repositories (`faa.games.ttt.R`, `faa.games.flappy.L`), so what the viewer
shows is what the training code played.
"""

from __future__ import annotations

import io
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from faa.games import common, flappy, ttt

# ---------------------------------------------------------------- tic-tac-toe: models with a visible decision


@dataclass
class TTTModel:
    """A player that can say how much it likes each cell. `scores(cells, player)` returns 9 numbers (NaN on a taken
    cell); the model plays the free cell with the highest score (ties: the first). `None` scores mean "no opinion"
    (a random player): the move is drawn with the rng."""

    name: str
    scores: Callable[[tuple, int], np.ndarray] | None
    note: str = ""

    def decision(self, cells, player: int, rng=None) -> tuple[int, np.ndarray | None]:
        """(cell, scores) the model would play now."""
        cells = tuple(int(c) for c in cells)
        free = [i for i in range(9) if cells[i] == 0]
        if self.scores is None:
            rng = rng or np.random.default_rng()
            return int(rng.choice(free)), None
        s = np.asarray(self.scores(cells, player), dtype=float)
        s = np.where([c == 0 for c in cells], s, np.nan)
        best = np.nanmax(s)
        return int(next(i for i in free if s[i] == best)), s


def table_model(name: str, Q: dict, note: str = "") -> TTTModel:
    """A Q table (`ttt.q_learn(...)["Q"]`): the score of a cell is Q(state, cell) from the model's own point of view."""

    def scores(cells, player):
        return np.asarray(Q.get(ttt.view_of(cells, player), np.zeros(9)), dtype=float)

    return TTTModel(name, scores, note or f"table of {len(Q)} states")


def perfect_model() -> TTTModel:
    """The exact solver: +1 the move wins, 0 it draws, -1 it loses (the value of the position after the move)."""

    def scores(cells, player):
        out = np.full(9, np.nan)
        for i in range(9):
            if cells[i] == 0:
                nxt = cells[:i] + (player,) + cells[i + 1 :]
                if ttt.R.line_winner(nxt):
                    out[i] = 1.0
                elif all(nxt):
                    out[i] = 0.0
                else:
                    out[i] = 0.0 - float(ttt.solve(nxt, 3 - player)[0])
        return out

    return TTTModel("perfect (solver)", scores, "never loses")


def tactician_model() -> TTTModel:
    """Win if you can (score 1), block if you must (0.5), else 0."""

    def scores(cells, player):
        game = ttt.R.TicTacToe.from_cells(cells, player)
        out = np.zeros(9)
        for who, value in ((3 - player, 0.5), (player, 1.0)):
            for m in game.winning_moves(who):
                out[m] = value
        return out

    return TTTModel("tactician", scores, "one move look-ahead")


def random_model() -> TTTModel:
    return TTTModel("random", None, "a free cell at random")


def net_model(name: str, w: np.ndarray, sizes: tuple[int, ...], cell: bool = False) -> TTTModel:
    """An evolved network: `cell=False` is the 18-feature net with 9 outputs, `cell=True` the cell-scoring net
    (`sizes = (11, h, 1)`, one forward pass per cell)."""

    def scores(cells, player):
        if cell:
            return common.forward(w, ttt.cached_cell_features(tuple(cells), player), sizes).ravel()
        return np.asarray(common.forward(w, ttt.features(ttt.state_json(cells, player)), sizes)).ravel()

    return TTTModel(name, scores, f"{common.n_weights(sizes)} weights")


class TTTMatch:
    """One game of a person (`me`, X moves first when `me == 1`) against a `TTTModel`; no widgets, so tests can drive it."""

    def __init__(self, model: TTTModel, me: int = 1, seed: int = 0):
        self.model, self.me, self.rng = model, me, np.random.default_rng(seed)
        self.game = ttt.R.TicTacToe.from_cells([0] * 9, 1)
        self.log: list[str] = []
        if self.me == 2:
            self.log.append(self._model_turn())

    @property
    def cells(self) -> tuple:
        return tuple(int(c) for c in self.game.cells)

    @property
    def over(self) -> bool:
        return bool(self.game.over)

    @property
    def my_turn(self) -> bool:
        return not self.over and self.game.turn == self.me

    def preview(self) -> tuple[int, np.ndarray | None]:
        """What the model would play on this board, as the side to move: (cell, scores of the 9 cells). On the person's
        turn it is the model's opinion of the position (the cell it would take in the person's place)."""
        return self.model.decision(self.cells, self.game.turn, self.rng)

    def _model_turn(self) -> str:
        cell, s = self.model.decision(self.cells, 3 - self.me, self.rng)
        self.game.play(cell)
        shown = "" if s is None else " (score {:+.2f})".format(s[cell])
        return f"{self.model.name} plays cell {cell}{shown}"

    def human(self, cell: int, step: bool = False) -> str:
        """The person plays `cell`; unless `step`, the model answers at once (else call `model_move`)."""
        if not self.my_turn or self.cells[cell] != 0:
            return "not possible"
        self.game.play(cell)
        self.log.append(f"you play cell {cell}")
        if not step and not self.over:
            self.log.append(self._model_turn())
        return self.log[-1]

    def model_move(self) -> str:
        if self.over or self.my_turn:
            return "not the model's turn"
        self.log.append(self._model_turn())
        return self.log[-1]

    def result(self) -> str:
        if not self.over:
            return ""
        w = self.game.winner
        return "draw" if w == 0 else ("you win" if w == self.me else f"{self.model.name} wins")


def play_widget(models: Sequence[TTTModel]):
    """Clickable board against a model chosen in a drop-down. 'show its decision first' prints, on every free cell, the
    score the model gives it and marks its choice with a star, before and after each of your moves; 'step by step' makes
    the model wait for the button 'let it play' so the decision can be read before it is played. Returns the widget box."""
    import ipywidgets as w

    models = list(models)
    state = {"match": None, "first": True}
    pick = w.Dropdown(options=[(m.name, i) for i, m in enumerate(models)], description="model")
    side = w.Dropdown(options=[("you start (X)", 1), ("model starts (you are O)", 2)], description="")
    show = w.Checkbox(value=True, description="show its decision first", indent=False)
    step = w.Checkbox(value=True, description="step by step", indent=False)
    new = w.Button(description="new game", button_style="info")
    go = w.Button(description="let it play", button_style="warning", disabled=True)
    msg = w.HTML()
    cells = [w.Button(layout=w.Layout(width="76px", height="56px")) for _ in range(9)]
    board = w.GridBox(cells, layout=w.Layout(grid_template_columns="repeat(3, 76px)"))
    mark = {0: "", 1: "X", 2: "O"}

    def refresh(*_):
        m = state["match"]
        cell_scores, choice = None, None
        if m is not None and not m.over and show.value:
            choice, cell_scores = m.preview()
        for i, b in enumerate(cells):
            c = m.cells[i] if m else 0
            b.disabled = bool(m is None or c or m.over or not m.my_turn)
            b.button_style = ""
            b.description = mark[c]
            if c == 0 and cell_scores is not None and not np.isnan(cell_scores[i]):
                b.description = ("★ " if i == choice else "") + f"{cell_scores[i]:+.2f}"
                b.button_style = "success" if i == choice else ""
            elif c == 0 and choice == i:
                b.description = "★"
        go.disabled = bool(m is None or m.over or m.my_turn)
        last = "<br>".join(m.log[-3:]) if m else ""
        who = m.model.name + (f" ({m.model.note})" if m.model.note else "") if m else ""
        msg.value = f"<b>{who}</b><br>{last}<br><b>{m.result() if m else 'pick a model and press new game'}</b>"

    def click(i):
        def handler(_):
            m = state["match"]
            if m is not None:
                m.human(i, step=step.value)
                refresh()
        return handler

    def restart(_=None):
        state["match"] = TTTMatch(models[int(pick.value or 0)], int(side.value or 0), seed=int(np.random.default_rng().integers(1 << 30)))
        refresh()

    def let_play(_):
        m = state["match"]
        if m is not None:
            m.model_move()
            refresh()

    for i, b in enumerate(cells):
        b.on_click(click(i))
    new.on_click(restart)
    go.on_click(let_play)
    show.observe(refresh, "value")
    refresh()
    return w.VBox([w.HBox([pick, side]), w.HBox([show, step, new, go]), board, msg])


# ---------------------------------------------------------------- Flappy Bird: a population that flies


def fly_population(population: np.ndarray, sizes: tuple[int, ...], difficulty: int = 3, seed: int = 0, max_frames: int = 600,
                   use: tuple = (0, 1, 2, 3), k: int = 1, act_threshold: float = 0.0) -> dict:  # fmt: skip
    """All networks of `population` fly in the SAME pipes (one world, one bird per row, as in the aigf server).
    Returns {"frames": [{"pipes": [(x, top, bottom)], "birds": [(row, y)]}], "alive_frames": frames survived per row}.
    Feature k > 1 stacks frames like `FlappyEnv`; the layout is `seed`, the first fitness layout of the demos."""
    import random

    random.seed(seed)
    world = flappy.L.World(difficulty=difficulty)
    n = len(population)
    for i in range(n):
        world.add_player(i, f"b{i}")
    world.update(flappy.DT)
    stacks = [common.FrameStack(k) for _ in range(n)]
    survived = np.zeros(n, dtype=int)
    frames = []
    for t in range(max_frames):
        state = world.dump()
        for i in list(world.players):
            x = flappy.features(state, f"b{i}")[list(use)]
            obs = stacks[i].push(x) if t else stacks[i].reset(x)
            if common.forward(np.asarray(population[i]), obs, sizes)[0] > act_threshold:
                world.player_click(i)
        world.update(flappy.DT)
        for i in world.collisions():
            world.players.pop(i, None)
        for i in world.players:
            survived[i] = t + 1
        frames.append({"pipes": [(p["px"], p["py_t"], p["py_b"]) for p in world.dump()["pipes"]],
                       "birds": [(i, pl.py) for i, pl in world.players.items()]})  # fmt: skip
        if not world.players:
            break
    return {"frames": frames, "alive_frames": survived}


def _draw(ax, frame: dict, n: int, best: int, title: str) -> None:
    from matplotlib.patches import Circle, Rectangle

    H, W = flappy.HEIGHT, flappy.WIDTH
    ax.clear()
    ax.set(xlim=(0, W), ylim=(H, 0), xticks=[], yticks=[], title=title)
    ax.set_facecolor("#dff3ff")
    for x, top, bottom in frame["pipes"]:
        ax.add_patch(Rectangle((x, 0), 60, top, color="#4caf50"))
        ax.add_patch(Rectangle((x, bottom), 60, H - bottom, color="#4caf50"))
    for i, y in frame["birds"]:
        ax.add_patch(Circle((230, y + 21), 14, color="#e07b00" if i == best else "#f2b24c", alpha=1.0 if i == best else 0.45, zorder=3 if i == best else 2))


def _png(fig) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=70)
    return buf.getvalue()


def flappy_live(n_pop: int = 24, n_gen: int = 12, hidden: int = 6, difficulty: int = 3, seed: int = 0, algo: str = "jade", init: str = "random", every: int = 1, step: int = 4, max_frames: int = 500, n_jobs: int = 1, display_frames: bool = True, delay: float = 0.0):  # fmt: skip
    """Train Flappy Bird networks (initial population `init`: "random" to watch the climb, "oblesa" to see how much a good start saves) with `algo` and watch each generation fly.

    After every `every`-th generation the whole population is replayed in the pipes of the first fitness layout (every
    `step`-th frame is drawn, `delay` seconds apart; the best bird of the generation is the opaque one). The title shows
    the generation, birds alive and best frames. Returns (Session, history of (generation, best, mean frames)).
    `display_frames=False` skips the drawing (headless runs)."""
    import time

    import matplotlib.pyplot as plt
    from IPython.display import Image, display, update_display

    from faa import neuro

    sizes = (4, hidden, 1)
    dim = common.n_weights(sizes)

    def fitness(wt):
        act = lambda x: common.forward(np.asarray(wt), x, sizes)[0] > 0  # noqa: E731
        return -flappy.evaluate(act, range(seed, seed + 3), difficulty=difficulty, max_steps=max_frames)

    fig, ax = plt.subplots(figsize=(5.0, 3.45), layout="constrained")
    plt.close(fig)
    handle = "flappy-live-%d" % id(fig)
    shown = [False]
    seen: list = []

    def on_generation(epoch, scores, population):
        best = int(np.argmin(scores))
        seen.append((epoch, float(-np.min(scores)), float(-np.mean(scores))))
        if not display_frames or epoch % every:
            return False
        run = fly_population(population, sizes, difficulty, seed, max_frames)
        for t in range(0, len(run["frames"]), step):
            fr = run["frames"][t]
            _draw(ax, fr, len(population), best, f"generation {epoch}   alive {len(fr['birds'])}/{len(population)}   frames: best {-np.min(scores):.0f}, mean {-np.mean(scores):.0f}")
            img = Image(data=_png(fig))
            if shown[0]:
                update_display(img, display_id=handle)
            else:
                display(img, display_id=handle)
                shown[0] = True
            if delay:
                time.sleep(delay)
        return False

    sess = neuro.evolve(fitness, dim, algo=algo, init=init, n_pop=n_pop, n_iter=n_gen, seed=seed, n_jobs=n_jobs, on_generation=on_generation)
    return sess, seen


def flappy_replay(w: np.ndarray, sizes: tuple[int, ...] = (4, 6, 1), difficulty: int = 3, seed: int = 1000, max_frames: int = 600, step: int = 2):
    """One network flies once: a `matplotlib` animation (`HTML(flappy_replay(...))` plays in the notebook)."""
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation

    run = fly_population(np.asarray(w)[None, :], sizes, difficulty, seed, max_frames)
    frames = run["frames"][::step]
    fig, ax = plt.subplots(figsize=(5.0, 3.45), layout="constrained")
    anim = FuncAnimation(fig, lambda t: _draw(ax, frames[t], 1, 0, f"frame {t * step}"), frames=len(frames), interval=1000 * flappy.DT * step)
    html = anim.to_jshtml()
    plt.close(fig)
    return html
