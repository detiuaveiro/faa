"""Fitness of a Battleship cell-scoring network: the mean number of shots needed to sink a fleet (MINIMISED).

The network sees five numbers per cell (placement density, open-hit neighbours, run of hits, parity, distance to the
centre) and scores the hundred cells with the same weights. The fleets are fixed by seed, so the fitness is
deterministic; the test fleets are other seeds."""

import numpy as np

from faa.games import battleship, common

SIZES = (5, 6, 1)
DIM = common.n_weights(SIZES)


class Fitness:
    def __init__(self, fleets: int = 8, offset: int = 0, sizes: tuple[int, ...] = SIZES):
        self.seeds, self.sizes = range(offset, offset + fleets), sizes

    def __call__(self, w) -> float:
        policy = battleship.net_policy_factory(np.asarray(w), self.sizes)
        return float(np.mean([battleship.play(policy, s) for s in self.seeds]))
