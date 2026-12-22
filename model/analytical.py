"""The spec's formulas for one layer: tiles, cycles, buffer accesses, utilization.

Used by the top-level tests and by the evaluation (eval/).
"""

# Cycles from the buffers and the controller, once per layer:
#   1  the weight buffer answers one cycle after the first read
#   1  the old output row is read when the last sums leave the array
#   1  the new output row is written
OVERHEAD = 3


def tiles(N, K, J):
    """(tiles along K, tiles along J)"""
    return -(-K // N), -(-J // N)


def layer_cycles(N, M, K, J, double=True, c=OVERHEAD):
    """Cycles for one layer. c is counted once per layer in both modes (see docs/phase3-notes.md)."""
    kt, jt = tiles(N, K, J)
    h = 3 * N - 2
    per_tile = max(M, h) if double else M + h
    return (kt * jt - 1) * per_tile + M + h + c


def access_counts(N, M, K, J):
    """Buffer rows read and written for one layer."""
    kt, jt = tiles(N, K, J)
    T = kt * jt
    return dict(w_reads=N * T, i_reads=M * T, o_reads=M * (T - jt), o_writes=M * T)


def utilization(N, M, K, J, cycles):
    """Useful multiply-accumulates (padding not counted) per PE and cycle."""
    return M * K * J / (N * N * cycles)
