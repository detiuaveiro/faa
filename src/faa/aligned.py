"""Structure-preserving breeding for small MLP genomes (layout of `faa.nn.NN.ravel`: W1 (out, in), b1, W2, b2, ...).

A hidden unit is its incoming row of `W_k`, its bias and its outgoing column of `W_{k+1}`; permuting the hidden units
leaves the network function unchanged, so two parents that compute alike can look unrelated as flat vectors and then
`x_r1 - x_r2` or a crossover is noise. `align` permutes a donor's units to match a target (Hungarian on the cosine
similarity of the incoming weights, greedy if scipy is missing); `Canonicalise` is a pyBlindOpt callback that aligns
the whole population to its current best after every generation (in place, no re-evaluation: the function is unchanged).
"""

import numpy as np

try:
    from scipy.optimize import linear_sum_assignment
except ImportError:  # greedy fallback
    linear_sum_assignment = None


def units(w: np.ndarray, sizes: tuple[int, ...]) -> list[tuple]:
    """Views (W_k, b_k, W_{k+1}) of the genome, one triple per hidden layer; edits go straight into `w`."""
    parts, begin = [], 0
    for i, o in zip(sizes[:-1], sizes[1:]):
        parts.append((w[begin : begin + o * i].reshape(o, i), w[begin + o * i : begin + o * i + o]))
        begin += o * i + o
    return [(parts[k][0], parts[k][1], parts[k + 1][0]) for k in range(len(sizes) - 2)]


def unit_matrix(w, sizes, layer: int = 0) -> np.ndarray:
    """(hidden, in + 1 + out) matrix of the genome view: in-weights row, bias, out-weights column of each unit."""
    W, b, Wn = units(np.asarray(w, dtype=float), sizes)[layer]
    return np.hstack([W, b[:, None], Wn.T])


def match(target: np.ndarray, donor: np.ndarray) -> np.ndarray:
    """perm such that donor[perm[j]] is the unit matched to target unit j (cosine similarity of the rows)."""
    a = target / (np.linalg.norm(target, axis=1, keepdims=True) + 1e-12)
    b = donor / (np.linalg.norm(donor, axis=1, keepdims=True) + 1e-12)
    sim = a @ b.T
    if linear_sum_assignment is not None:
        return linear_sum_assignment(-sim)[1]
    perm, free = np.full(len(a), -1), set(range(len(b)))
    for flat in np.argsort(-sim, axis=None):
        j, k = divmod(int(flat), len(b))
        if perm[j] < 0 and k in free:
            perm[j] = k
            free.discard(k)
    return perm


def align(donor: np.ndarray, target: np.ndarray, sizes: tuple[int, ...]) -> np.ndarray:
    """Copy of `donor` with its hidden units permuted to match `target` (incoming weights + bias); same function."""
    out = np.array(donor, dtype=float)
    ref = np.asarray(target, dtype=float)
    for layer, (W, b, Wn) in enumerate(units(out, sizes)):
        k = W.shape[1] + 1
        perm = match(unit_matrix(ref, sizes, layer)[:, :k], np.hstack([W, b[:, None]]))
        W[:], b[:], Wn[:] = W[perm].copy(), b[perm].copy(), Wn[:, perm].copy()
    return out


def canonicalise(population: np.ndarray, best: np.ndarray, sizes) -> None:
    """Align every row of `population` to `best`, in place."""
    for i in range(len(population)):
        population[i] = align(population[i], best, sizes)


class Canonicalise:
    """pyBlindOpt callback: align every individual to the current best, in place (no change of any score)."""

    def __init__(self, sizes):
        self.sizes = tuple(sizes)

    def __call__(self, epoch, scores, population):
        canonicalise(population, population[int(np.argmin(scores))].copy(), self.sizes)
        return False
