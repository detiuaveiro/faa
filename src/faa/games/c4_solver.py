"""Depth-limited Connect Four solver: bitboard negamax with alpha-beta, a transposition table, centre-first move order
and a heuristic leaf (open twos and threes). The yardstick that is stronger than the one-move tactician.

Board convention of `connect4` (6 x 7 numpy array, 0 empty, 1 and 2 the players, row 0 on top). Python ints are the
bitboards: column `c` owns the bits `7 c .. 7 c + 5` (bottom row first) and bit `7 c + 6` stays empty as a sentinel.

    best_moves(board, me, depth) -> set of columns with the best value (me is on turn)
    value(board, me, depth)      -> that value; |v| >= 10000 is a forced win (+) or loss (-) inside the horizon
    ab_policy(depth, noise)      -> policy(game, player, rng) like `connect4.tactical_policy`

Every call starts with an empty table, so a result never depends on earlier calls (reproducible in worker processes).
"""

import numpy as np

ROWS, COLS = 6, 7
H = ROWS + 1
WIN = 10000  # a win with `d` plies left scores WIN + d: faster wins (and slower losses) are preferred
ORDER = (3, 2, 4, 1, 5, 0, 6)
BOTTOM = sum(1 << (H * c) for c in range(COLS))
FULL = sum(((1 << ROWS) - 1) << (H * c) for c in range(COLS))
COLUMN = tuple(((1 << ROWS) - 1) << (H * c) for c in range(COLS))
TWO, THREE = 3, 12  # heuristic weights of a live window with two or three discs (no disc of the opponent)


def _windows() -> tuple[int, ...]:
    out = []
    for c in range(COLS):
        for h in range(ROWS):
            for dc, dh in ((1, 0), (0, 1), (1, 1), (1, -1)):
                cells = [(c + i * dc, h + i * dh) for i in range(4)]
                if all(0 <= x < COLS and 0 <= y < ROWS for x, y in cells):
                    out.append(sum(1 << (H * x + y) for x, y in cells))
    return tuple(out)


WINDOWS = _windows()  # 69 windows


def to_bits(board, me: int) -> tuple[int, int]:
    """(my discs, all discs) as bitboards from a (6, 7) board."""
    mine = mask = 0
    for r, row in enumerate(np.asarray(board).tolist()):
        for c, v in enumerate(row):
            if v:
                bit = 1 << (H * c + ROWS - 1 - r)
                mask |= bit
                if v == me:
                    mine |= bit
    return mine, mask


def connects(p: int) -> bool:
    """Four in a line anywhere in the bitboard `p`."""
    m = p & (p >> H)
    if m & (m >> 2 * H):
        return True
    m = p & (p >> (H - 1))
    if m & (m >> 2 * (H - 1)):
        return True
    m = p & (p >> (H + 1))
    if m & (m >> 2 * (H + 1)):
        return True
    m = p & (p >> 1)
    return bool(m & (m >> 2))


def heuristic(mine: int, theirs: int) -> int:
    """Live windows of the player on turn minus those of the opponent (twos and threes only)."""
    s = 0
    for w in WINDOWS:
        a, b = (mine & w).bit_count(), (theirs & w).bit_count()
        if b == 0:
            s += THREE if a == 3 else TWO if a == 2 else 0
        elif a == 0:
            s -= THREE if b == 3 else TWO if b == 2 else 0
    return s


class _Search:
    def __init__(self):
        self.table: dict = {}

    def negamax(self, pos: int, mask: int, depth: int, alpha: int, beta: int) -> int:
        """Value for the player on turn (`pos` = his discs); exact inside (alpha, beta), a bound outside."""
        key = (pos, mask)
        hit = self.table.get(key)
        lo, hi = -WIN * 2, WIN * 2
        if hit is not None and hit[0] >= depth:
            lo, hi = hit[1], hit[2]
            if lo >= beta:
                return lo
            if hi <= alpha:
                return hi
            if lo == hi:
                return lo
            alpha, beta = max(alpha, lo), min(beta, hi)
        possible = (mask + BOTTOM) & FULL
        if not possible:
            return 0
        if depth == 0:
            return heuristic(pos, mask ^ pos)
        for c in ORDER:  # a move that wins at once ends the node
            move = possible & COLUMN[c]
            if move and connects(pos | move):
                return WIN + depth
        a0, best = alpha, -WIN * 2
        for c in ORDER:
            move = possible & COLUMN[c]
            if not move:
                continue
            v = -self.negamax(mask ^ pos, mask | move, depth - 1, -beta, -alpha)
            if v > best:
                best = v
                alpha = max(alpha, v)
                if alpha >= beta:
                    break
        if best <= a0:
            hi = best
        elif best >= beta:
            lo = best
        else:
            lo = hi = best
        self.table[key] = (depth, lo, hi)
        return best


def _root(board, me: int, depth: int) -> dict[int, int]:
    """Exact value of every playable column (ties are exact: each move is searched with the window (best - 1, inf))."""
    pos, mask = to_bits(board, me)
    possible = (mask + BOTTOM) & FULL
    search, values, best = _Search(), {}, -WIN * 2
    for c in ORDER:
        move = possible & COLUMN[c]
        if not move:
            continue
        if connects(pos | move):
            values[c] = WIN + depth
        else:
            values[c] = -search.negamax(mask ^ pos, mask | move, depth - 1, -WIN * 2, -(best - 1))
        best = max(best, values[c])
    return values


def best_moves(board, me: int, depth: int = 6) -> set[int]:
    """Columns with the best value for `me` (on turn) at this depth."""
    values = _root(board, me, depth)
    top = max(values.values())
    return {c for c, v in values.items() if v == top}


def value(board, me: int, depth: int = 6) -> float:
    return float(max(_root(board, me, depth).values()))


def ab_policy(depth: int = 4, noise: float = 0.0):
    """Policy of the alpha-beta player; ties are broken with `rng`, and with probability `noise` the move is random."""

    def policy(game, player, rng) -> int:
        legal = game.valid_actions()
        if noise and rng.random() < noise:
            return int(rng.choice(legal))
        return int(rng.choice(sorted(best_moves(game.board, player, depth))))

    return policy
