"""Neuroevolution for the course games: the weights of a small network are the genome, the fitness is the outcome of
playing the game, and pyBlindOpt searches (JADE, DE, EGWO) from an OBLESA (or Sobol, or random) population.

`evolve` is one session; calling it again with `pop=` (the final population of the previous session) and `inject=`
(champions of earlier sessions) is how the curriculum of Class 13 moves from "moves" to a tournament and then to the
perfect agent.
"""

import typing
from dataclasses import dataclass, field

import numpy as np
import pyBlindOpt as bo
import pyBlindOpt.utils as butils


@dataclass
class Session:
    """Result of one session of evolution. All scores are fitness values (MINIMISED)."""

    best: np.ndarray
    score: float
    pop: np.ndarray
    scores: np.ndarray
    history: list = field(default_factory=list)  # (epoch, best, mean, spread) per generation
    evals: int = 0


class Decoded:
    """Fitness wrapper for genomes in [0, 1] (`unit=True`): the network gets the weights `2 u - 1` in [-1, 1] and the
    activation `act`, set in the worker too (a process pool does not share module variables)."""

    def __init__(self, fitness, act: str = "tanh", unit: bool = False):
        self.fitness, self.act, self.unit = fitness, act, unit

    def __call__(self, u):
        from faa.games import common

        common.set_activation(self.act)
        return self.fitness(2.0 * np.asarray(u) - 1.0 if self.unit else u)


def initial_population(fitness, dim: int, n_pop: int, init: str, bound: float, seed: int, n_jobs: int = 1, selection: str = "best", lo: float | None = None) -> np.ndarray:
    """"oblesa" (Sobol points, their opposites, ESS probes; keeps the best `n_pop` of ~3 n_pop evaluated),
    "sobol" or "random"."""
    low = -bound if lo is None else lo
    bounds = np.tile([low, bound], (dim, 1)).astype(float)
    rng = np.random.default_rng(seed)
    if init == "oblesa":  # selection: "best" (greedy), "prob" (roulette: keeps diversity), "maximin" (spread over the fittest)
        return bo.init.oblesa(fitness, bounds, population=butils.SobolSampler(rng), n_pop=n_pop, selection=selection, seed=seed, n_jobs=n_jobs)
    if init == "sobol":
        return butils.SobolSampler(rng).sample(n_pop, bounds)
    return rng.uniform(low, bound, (n_pop, dim))


def evolve(fitness, dim: int, *, algo: str = "jade", init: str = "oblesa", pop: np.ndarray | None = None,
           inject: list | None = None, n_pop: int = 40, n_iter: int = 40, bound: float = 3.0, seed: int = 0,
           n_jobs: int = 1, patience: int | None = None, selection: str = "best", act: str = "tanh", unit: bool = False, op: str = "plain", sizes: tuple | None = None, mutate: str | None = None, on_generation=None) -> Session:  # fmt: skip
    """One session of evolution; `fitness(w) -> float` is minimised.

    `pop` continues from a previous population; `inject` replaces its worst members by earlier champions (the
    curriculum of the game agents). `algo` is "jade" (DE current-to-pbest/1 with adaptive F and CR), "de"
    (best/1/bin, fixed F and CR) or "egwo" (enhanced grey wolf). `selection` is the OBLESA selection ("best", "prob",
    "maximin"); `act="relu"` and `unit=True` search weights in [0, 1] (decoded to [-1, 1]) for a ReLU network; the champion
    in `best` is returned decoded, ready for the policy. `on_generation(epoch, scores, population)` is called after every
    generation with the weights as the policy reads them (the live Flappy Bird viewer, `faa.games.viewer`).

    `op="aligned"` (needs `sizes`, the MLP layer sizes) is structure-preserving breeding: the starting population and,
    after every generation, all individuals have their hidden units permuted to match the best one
    (`faa.aligned.Canonicalise`, a callback that edits the population in place; scores do not change, no extra
    evaluations), so the difference vectors and crossovers of JADE, DE and EGWO mix units that play the same role."""
    from faa.games import common as _games

    _games.set_activation(act)
    if unit:
        fitness, bound, low = Decoded(fitness, act, True), 1.0, 0.0
    else:
        fitness, low = Decoded(fitness, act), -bound  # always wrapped: pooled workers must not keep the activation of an earlier run
    bounds = np.tile([low, bound], (dim, 1)).astype(float)
    evals = [0]
    if pop is None:
        pop = initial_population(fitness, dim, n_pop, init, bound, seed, n_jobs, selection, low)
        evals[0] += 3 * n_pop if init == "oblesa" else 0
    pop = np.array(pop, dtype=float)
    if inject:
        scores = np.array([fitness(w) for w in pop]) if len(inject) else None
        assert scores is not None
        worst = np.argsort(scores)[::-1][: len(inject)]
        for slot, champion in zip(worst, inject):
            pop[slot] = champion
    history: list = []

    def record(epoch, scores, population):
        history.append((epoch, float(np.min(scores)), float(np.mean(scores)), float(np.mean(np.std(population, axis=0)))))
        return False

    callbacks: list = [record]
    if on_generation is not None:  # live viewers: on_generation(epoch, scores, population decoded for the policy) -> None

        def watch(epoch, scores, population):
            on_generation(epoch, scores, 2.0 * np.asarray(population) - 1.0 if unit else np.asarray(population))
            return False

        callbacks.append(watch)
    if op == "aligned":
        from faa import aligned

        assert sizes is not None, "op='aligned' needs the MLP sizes"
        aligned.canonicalise(pop, pop[0].copy(), sizes)
        callbacks.insert(0, aligned.Canonicalise(sizes))
    if mutate == "ess":  # optional: replace the worst 20% by ESS points in unexplored space after 8 stale epochs
        cb = typing.cast(typing.Any, bo.callback)  # EmptySpaceMutation is in the pyBlindOpt git head, not in the 0.6 release
        callbacks.append(cb.EmptySpaceMutation(bounds, fraction=0.2, seed=seed, trigger=cb.StagnationTrigger(patience=8)))
    if patience:
        callbacks.append(bo.callback.PatienceStopping(patience=patience, min_delta=1e-6))
    common: dict = dict(population=pop, n_iter=n_iter, n_jobs=n_jobs, seed=seed, callback=callbacks)
    if algo == "egwo":
        opt = bo.EGWO(fitness, bounds, **common)
    elif algo == "de":
        opt = bo.DifferentialEvolution(fitness, bounds, variant="best/1/bin", F=0.5, cr=0.9, **common)
    else:
        opt = bo.DifferentialEvolution(fitness, bounds, variant="current-to-pbest/1/bin", policy="jade", **common)
    best, score = opt.optimize()
    evals[0] += len(pop) * (len(history) + 1)
    best = 2.0 * np.asarray(best) - 1.0 if unit else np.asarray(best)
    return Session(best, float(score), opt.pop.copy(), np.asarray(opt.scores).copy(), history, evals[0])
