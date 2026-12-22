"""Integer reference for the accelerator: Y = X x W on INT8 inputs.

matmul_int8   the answer every later test is compared with
iter_tiles    the N x N tile order the FSM uses (all K-tiles of one group
              of N output columns, then the next group)
tiled_matmul  the same product computed tile by tile, as the hardware does
"""
import numpy as np

INT32_MIN, INT32_MAX = -(2**31), 2**31 - 1


def as_int8(name, a):
    """Return `a` as a 2-D int8 array. Refuses values that would be changed by the cast."""
    a = np.asarray(a)
    if a.ndim != 2:
        raise ValueError(f"{name} must be 2-D, got shape {a.shape}")
    if not np.issubdtype(a.dtype, np.integer):
        raise TypeError(f"{name} must hold integers, got {a.dtype}")
    if a.size and (a.min() < -128 or a.max() > 127):
        raise ValueError(f"{name} has values outside INT8")
    return a.astype(np.int8)


def _to_int32(y):
    if y.size and (y.min() < INT32_MIN or y.max() > INT32_MAX):
        raise OverflowError("result does not fit in INT32")
    return y.astype(np.int32)


def matmul_int8(X, W):
    """X (M x K) times W (K x J), computed in int64 and checked to fit INT32."""
    X, W = as_int8("X", X), as_int8("W", W)
    if X.shape[1] != W.shape[0]:
        raise ValueError(f"inner sizes differ: X {X.shape}, W {W.shape}")
    return _to_int32(X.astype(np.int64) @ W.astype(np.int64))


def iter_tiles(X, W, N):
    """Yield (j0, first, X_tile, W_tile) in hardware order.

    X_tile is M x N and W_tile is N x N, zero-padded at the edges. j0 is the
    first output column of the group. `first` marks the K-tile that overwrites
    the output buffer; the others accumulate.
    """
    X, W = as_int8("X", X), as_int8("W", W)
    if X.shape[1] != W.shape[0]:
        raise ValueError(f"inner sizes differ: X {X.shape}, W {W.shape}")
    M, (K, J) = X.shape[0], W.shape
    pad_k, pad_j = -K % N, -J % N
    Xp = np.pad(X, ((0, 0), (0, pad_k)))
    Wp = np.pad(W, ((0, pad_k), (0, pad_j)))
    for j0 in range(0, J + pad_j, N):
        for k0 in range(0, K + pad_k, N):
            yield j0, k0 == 0, Xp[:, k0:k0 + N], Wp[k0:k0 + N, j0:j0 + N]


def tiled_matmul(X, W, N):
    """Same result as matmul_int8, built from N x N tiles."""
    X, W = as_int8("X", X), as_int8("W", W)
    M, J = X.shape[0], W.shape[1]
    out = np.zeros((M, J + (-J % N)), dtype=np.int64)
    for j0, first, Xt, Wt in iter_tiles(X, W, N):
        part = matmul_int8(Xt, Wt)
        if first:
            out[:, j0:j0 + N] = part
        else:
            out[:, j0:j0 + N] += part
    return _to_int32(out[:, :J])
