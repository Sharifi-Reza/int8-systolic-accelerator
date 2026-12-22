"""Array tests (Phase 2): input skew + N x N array + output de-skew. Run with `make array` in tb/.

Every result is compared with matmul_int8 (NumPy). In addition the driver compares every PE with
the Phase 0 cycle model after every clock edge.
"""
import cocotb
import numpy as np

from array_driver import SEED, make_core
from golden import matmul_int8


def check(tiles, outputs, what=""):
    for t, ((X, W), Y) in enumerate(zip(tiles, outputs)):
        want = matmul_int8(X, W)
        if not np.array_equal(Y, want):
            m, j = np.argwhere(Y != want)[0]
            raise AssertionError(f"{what} tile {t}, vector {m}, column {j}: got {Y[m, j]}, "
                                 f"expected {want[m, j]}; SEED={SEED}")


def random_tiles(core, Ms):
    return [(core.rand8((M, core.N)), core.rand8((core.N, core.N))) for M in Ms]


@cocotb.test()
async def single_tiles(dut):
    """M = 1 to 50. Each takes M + 3N - 2 cycles from first weight load to last row of sums."""
    core = await make_core(dut)
    for M in range(1, 51):
        tiles = random_tiles(core, [M])
        out, cycles, _ = await core.run_tiles(tiles)
        check(tiles, out, f"M={M}")
        assert cycles == M + 3 * core.N - 2, (M, cycles)


@cocotb.test()
async def back_to_back_tiles(dut):
    """Different weights per tile, M below, at and above 3N - 2, preload at s + 2N - 2."""
    core = await make_core(dut)
    h = core.h
    choices = [1, max(1, h - 1), h, h + 1, h + 9]
    for n in range(12):
        # The first two runs cover every length, the others are random.
        Ms = choices if n == 0 else choices[::-1] if n == 1 else core.rng.choice(choices, 4)
        tiles = random_tiles(core, Ms)
        out, cycles, _ = await core.run_tiles(tiles)
        check(tiles, out, f"M={list(Ms)}")
        assert cycles == sum(max(M, h) for M in Ms[:-1]) + Ms[-1] + h, (Ms, cycles)


@cocotb.test()
async def extreme_values(dut):
    """All corners of INT8. -128 x -128 in every PE gives the largest partial sum."""
    core = await make_core(dut)
    N = core.N
    tiles = [(np.full((2, N), x), np.full((N, N), w)) for x in (-128, 127) for w in (-128, 127)]
    out, _, _ = await core.run_tiles(tiles)
    check(tiles, out)
    assert out[0][0, 0] == N * 16384


@cocotb.test()
async def preload_one_cycle_early_breaks_one_pe(dut):
    """Shows that 2N - 2 is tight: one cycle earlier, PE(N-1,N-1) loses its weight too soon."""
    core = await make_core(dut)
    N = core.N
    if N == 1:
        cocotb.log.info("skipped: at N = 1 the preload cannot be early, 2N - 2 is 0")
        return
    tiles = random_tiles(core, [core.h + 3, core.h + 3])
    (XA, WA), (XB, WB) = tiles
    WA[N - 1, N - 1], WA[N - 2, N - 1] = 5, -7      # make sure the two weights differ
    XA[0, N - 1] = 1                                # and that the difference shows
    out, _, _ = await core.run_tiles(tiles, preload_shift=-1)
    W_wrong = WA.copy()
    W_wrong[N - 1, N - 1] = WA[N - 2, N - 1]
    assert np.array_equal(out[0], matmul_int8(XA, W_wrong))
    assert not np.array_equal(out[0], matmul_int8(XA, WA))
    assert np.array_equal(out[1], matmul_int8(XB, WB))


@cocotb.test()
async def gaps_and_stalls(dut):
    """Invalid cycles inside a tile, and cycles with en low, must not change any result."""
    core = await make_core(dut)
    for gaps, stalls in ((0.3, 0.0), (0.0, 0.3), (0.3, 0.3)):
        for _ in range(3):
            tiles = random_tiles(core, core.rng.integers(1, core.h + 6, 3))
            out, _, _ = await core.run_tiles(tiles, gaps=gaps, stalls=stalls)
            check(tiles, out, f"gaps={gaps} stalls={stalls}")


@cocotb.test()
async def reset_in_mid_tile(dut):
    """A one-cycle reset at any point leaves no old sum, flag, weight or valid bit behind."""
    core = await make_core(dut)
    N = core.N
    for busy in range(1, 4 * N + 2):
        for c in range(busy):
            await core.step(valid=1, swap=int(c == N), load_w=int(c < N))
        await core.step(rst=1, valid=1, swap=1, load_w=1)
        assert int(dut.valid_out.value) == 0 and int(dut.sum_out.value) == 0
        tiles = random_tiles(core, [2])
        out, _, _ = await core.run_tiles(tiles)
        check(tiles, out, f"reset after {busy} cycles")


@cocotb.test()
async def random_control_and_data(dut):
    """2,000 cycles with every input random. The driver compares all registers with the model."""
    core = await make_core(dut)
    p = core.coin
    for _ in range(2000):
        await core.step(valid=int(p() < 0.7), swap=int(p() < 0.2), load_w=int(p() < 0.4),
                        en=int(p() < 0.8), rst=int(p() < 0.01))
