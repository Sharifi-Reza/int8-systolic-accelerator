"""Phase 0 tests. Run from the repo root: python -m pytest model/test_model.py -s

Every random test derives its generator from SEED and its own parameters, so
any failure can be replayed on its own. Override with SEED=<n>.
"""
import os

import numpy as np
import pytest

from cycle_model import run_tiles
from golden import iter_tiles, matmul_int8, tiled_matmul

SEED = int(os.environ.get("SEED", "2026"))
NS = [1, 2, 3, 4, 8]


@pytest.fixture(scope="module", autouse=True)
def _print_seed():
    print(f"\nSEED={SEED}")


def rand8(rng, shape):
    return rng.integers(-128, 128, shape, dtype=np.int8)


def tile_cycles(M, N):
    return M + 3 * N - 2


# ------------------------------------------------------------------ golden.py

def test_matmul_matches_plain_python():
    rng = np.random.default_rng([SEED, 1])
    X, W = rand8(rng, (5, 7)), rand8(rng, (7, 4))
    want = [[sum(int(X[m, k]) * int(W[k, j]) for k in range(7)) for j in range(4)] for m in range(5)]
    assert matmul_int8(X, W).tolist() == want


def test_matmul_extremes_and_checks():
    Y = matmul_int8(np.full((1, 196), -128), np.full((196, 1), -128))
    assert Y.dtype == np.int32 and Y[0, 0] == 196 * 16384
    with pytest.raises(ValueError):
        matmul_int8([[128]], [[1]])
    with pytest.raises(TypeError):
        matmul_int8([[1.0]], [[1]])
    with pytest.raises(OverflowError):
        matmul_int8(np.full((1, 2**17), -128), np.full((2**17, 1), -128))


@pytest.mark.parametrize("N", [1, 2, 3, 4, 8, 16])
def test_tiled_matmul(N):
    rng = np.random.default_rng([SEED, 2, N])
    for _ in range(60):
        M, K, J = rng.integers(1, 41, 3)
        X, W = rand8(rng, (M, K)), rand8(rng, (K, J))
        assert np.array_equal(tiled_matmul(X, W, N), matmul_int8(X, W)), (M, K, J)


# ------------------------------------------------------------- cycle_model.py

@pytest.mark.parametrize("N", NS)
def test_single_tile(N):
    """Exact result and M + 3N - 2 cycles, with random power-up state and junk on idle inputs."""
    rng = np.random.default_rng([SEED, 3, N])
    for M in list(range(1, 51)) * 2:
        X, W = rand8(rng, (M, N)), rand8(rng, (N, N))
        r = run_tiles([(X, W)], rng=rng)
        assert np.array_equal(r.outputs[0], matmul_int8(X, W)), M
        assert r.cycles == tile_cycles(M, N), M


@pytest.mark.parametrize("N", NS)
def test_extremes_fit_psw(N):
    """The model raises if a partial sum leaves PSW = 16 + clog2(N) bits."""
    for x in (-128, 127):
        for w in (-128, 127):
            X, W = np.full((3, N), x), np.full((N, N), w)
            assert np.array_equal(run_tiles([(X, W)]).outputs[0], matmul_int8(X, W))


@pytest.mark.parametrize("N", NS)
def test_back_to_back(N):
    """Random tile sequences with M below, at and above 3N - 2, mixed within a run."""
    rng = np.random.default_rng([SEED, 4, N])
    h = 3 * N - 2
    for _ in range(40):
        Ms = rng.choice([1, max(1, h - 1), h, h + 1, h + 9], size=rng.integers(2, 6))
        tiles = [(rand8(rng, (M, N)), rand8(rng, (N, N))) for M in Ms]
        r = run_tiles(tiles, rng=rng)
        for t, (X, W) in enumerate(tiles):
            assert np.array_equal(r.outputs[t], matmul_int8(X, W)), (Ms, t)
        assert r.cycles == sum(max(M, h) for M in Ms[:-1]) + tile_cycles(Ms[-1], N)


@pytest.mark.parametrize("N", [2, 3, 4, 8])
def test_preload_one_cycle_early(N):
    """Only PE(N-1,N-1) goes wrong, and it gets W[N-2][N-1] of its own tile."""
    rng = np.random.default_rng([SEED, 5, N])
    M = 3 * N + 5
    tiles = [(rand8(rng, (M, N)), rand8(rng, (N, N))) for _ in range(2)]
    (XA, WA), (XB, WB) = tiles
    WA[N - 1, N - 1], WA[N - 2, N - 1] = 5, -7  # make sure the two weights differ
    r = run_tiles(tiles, preload_shift=-1)
    W_wrong = WA.copy()
    W_wrong[N - 1, N - 1] = WA[N - 2, N - 1]
    assert np.array_equal(r.outputs[0], matmul_int8(XA, W_wrong))
    assert not np.array_equal(r.outputs[0], matmul_int8(XA, WA))
    assert np.array_equal(r.outputs[1], matmul_int8(XB, WB))


@pytest.mark.parametrize("N", NS)
def test_next_tile_one_cycle_early(N):
    """The other end of the bound: starting at s + 3N - 3 breaks only PE(0,0) of the next tile."""
    rng = np.random.default_rng([SEED, 8, N])
    tiles = [(rand8(rng, (1, N)) | 1, rand8(rng, (N, N))) for _ in range(2)]
    (XA, WA), (XB, WB) = tiles
    if N == 1:  # 3N - 3 = 0: both tiles would need the same cycle
        with pytest.raises(ValueError):
            run_tiles(tiles, start_shift=-1)
        return
    WB[0, 0], WB[1, 0] = 5, -7  # make sure the two weights differ
    r = run_tiles(tiles, start_shift=-1)
    W_wrong = WB.copy()
    W_wrong[0, 0] = WB[1, 0]  # the last row of the preload has not arrived yet
    assert np.array_equal(r.outputs[0], matmul_int8(XA, WA))
    assert np.array_equal(r.outputs[1], matmul_int8(XB, W_wrong))
    assert not np.array_equal(r.outputs[1], matmul_int8(XB, WB))


@pytest.mark.parametrize("N", [2, 3, 4, 8])
def test_waiting_must_send_bubbles_not_drop_en(N):
    """For M < 3N - 2 the array has to keep moving while the next preload finishes."""
    rng = np.random.default_rng([SEED, 6, N])
    tiles = [(rand8(rng, (1, N)) | 1, rand8(rng, (N, N))) for _ in range(2)]
    want = [matmul_int8(X, W) for X, W in tiles]
    ok = run_tiles(tiles)
    assert all(np.array_equal(a, b) for a, b in zip(ok.outputs, want))
    frozen = run_tiles(tiles, freeze_when_waiting=True)
    assert not all(np.array_equal(a, b) for a, b in zip(frozen.outputs, want))


@pytest.mark.parametrize("N", [2, 3, 4])
def test_whole_layer(N):
    """A full (M, K, J) product through the array, against the double-buffered cycle formula."""
    rng = np.random.default_rng([SEED, 7, N])
    for _ in range(12):
        M, K, J = rng.integers(1, 15, 3)
        X, W = rand8(rng, (M, K)), rand8(rng, (K, J))
        plan = list(iter_tiles(X, W, N))
        r = run_tiles([(Xt, Wt) for _, _, Xt, Wt in plan], rng=rng)
        out = np.zeros((M, J + (-J % N)), np.int64)
        for (j0, first, _, _), part in zip(plan, r.outputs):
            out[:, j0:j0 + N] = part + (0 if first else out[:, j0:j0 + N])
        assert np.array_equal(out[:, :J], matmul_int8(X, W)), (M, K, J)
        T = len(plan)
        assert r.cycles == (T - 1) * max(M, 3 * N - 2) + tile_cycles(M, N)
