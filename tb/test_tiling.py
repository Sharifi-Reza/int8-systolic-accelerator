"""Top-level tests (Phase 3): matrices of any size through accel_top. Run with `make top` in tb/.

Accel.layer() checks three things for every layer: the sums against matmul_int8 (NumPy), the cycle
counter against the spec's formula, and the four access counters against the spec's counts.
Layers run one after another without a reset and the buffers are never cleared, so anything left
over from the previous layer would show.
"""
import cocotb
import numpy as np
from cocotb.triggers import FallingEdge

from accel_driver import make_accel
from analytical import access_counts, layer_cycles, tiles, utilization
from golden import matmul_int8


@cocotb.test()
async def small_sizes(dut):
    """Sizes around one and two tiles, with M below, at and above 3N - 2."""
    acc = await make_accel(dut)
    N, h = acc.N, acc.h
    sizes = sorted({1, N - 1, N, N + 1, 2 * N, 2 * N + 1} - {0})
    batches = sorted({1, 2, max(1, h - 1), h, h + 1})
    combos = [(M, K, J) for M in batches for K in sizes for J in sizes]
    if N >= 16:                     # all of them take too long, so take a third
        combos = [combos[i] for i in acc.rng.permutation(len(combos))[:len(combos) // 3]]
    for M, K, J in combos:
        await acc.layer(acc.rand8(M, K), acc.rand8(K, J))
    acc.report()


@cocotb.test()
async def random_sizes(dut):
    """Random (M, K, J), up to 5 x 4 tiles."""
    acc = await make_accel(dut)
    N = acc.N
    for _ in range(12 if N >= 16 else 40):
        M = int(acc.rng.integers(1, 2 * acc.h + 4))
        K, J = int(acc.rng.integers(1, 5 * N + 1)), int(acc.rng.integers(1, 4 * N + 1))
        await acc.layer(acc.rand8(M, K), acc.rand8(K, J))
    acc.report()


@cocotb.test()
async def one_vector_many_tiles(dut):
    """M = 1 and 2 with many K-tiles: the output row is read again as soon as possible.

    At N = 1 and M = 1 this is the case in the spec's Phase 3 pitfall.
    """
    acc = await make_accel(dut)
    for M in (1, 2, 1):
        await acc.layer(acc.rand8(M, 12 * acc.N), acc.rand8(12 * acc.N, 2 * acc.N))
    acc.report()


@cocotb.test()
async def extreme_values(dut):
    """All -128 and all 127 at K = 196, the largest K of the network."""
    acc = await make_accel(dut)
    for x in (-128, 127):
        for w in (-128, 127):
            Y, _, _ = await acc.layer(np.full((2, 196), x), np.full((196, 2), w))
            assert (Y == 196 * x * w).all()
    acc.report()


@cocotb.test()
async def network_layers(dut):
    """Both layers of the MNIST network at M = 100. At N = 8 they are the spec's worked example."""
    acc = await make_accel(dut)
    M = 100
    # Cycles (double, single) and counts copied from the spec by hand; 3 cycles of overhead on top.
    spec = {196: ((20022, 24400), dict(w_reads=1600, i_reads=20000, o_reads=19200, o_writes=20000)),
            64: ((1622, 1952), dict(w_reads=128, i_reads=1600, o_reads=1400, o_writes=1600))}
    for K, J in ((196, 64), (64, 10)):
        if not acc.fits(M, K, J):
            cocotb.log.info("%d->%d skipped: at N = %d it needs larger buffers", K, J, acc.N)
            continue
        _, cycles, counts = await acc.layer(acc.rand8(M, K), acc.rand8(K, J))
        if acc.N == 8:
            assert cycles == spec[K][0][0 if acc.double else 1] + 3
            assert counts == spec[K][1]
        cocotb.log.info("%d->%d, M=%d: %d cycles, utilization %.1f%%, %s", K, J, M, cycles,
                        100 * utilization(acc.N, M, K, J, cycles), counts)
    acc.report()


@cocotb.test()
async def buffer_accesses_follow_the_tile_order(dut):
    """Watch the buffer ports: every row, in order, and the output writes in the right mode."""
    acc = await make_accel(dut)
    N, d = acc.N, dut
    M, K, J = acc.h + 1, 2 * N + 1, N + 1
    kt, jt = tiles(N, K, J)
    seen = dict(w=[], i=[], o_read=[], o_write=[])

    async def watch():
        while True:                 # starts in the middle of the first busy cycle
            if int(d.w_re.value):
                seen["w"].append(int(d.w_raddr.value))
            if int(d.i_re.value):
                seen["i"].append(int(d.i_raddr.value))
            if int(d.o_re.value):
                seen["o_read"].append(int(d.o_raddr.value))
            if int(d.o_we.value):
                seen["o_write"].append((int(d.o_waddr.value), int(d.o_acc.value)))
            await FallingEdge(d.clk)

    await acc.layer(acc.rand8(M, K), acc.rand8(K, J), while_busy=watch)
    assert seen["w"] == [t * N + r for t in range(kt * jt) for r in reversed(range(N))]
    assert seen["i"] == [a * M + m for _ in range(jt) for a in range(kt) for m in range(M)]
    assert seen["o_read"] == [b * M + m for b in range(jt) for _ in range(1, kt) for m in range(M)]
    assert seen["o_write"] == [(b * M + m, int(a > 0))
                               for b in range(jt) for a in range(kt) for m in range(M)]


def last_write(dut):
    """High in the last busy cycle of a layer."""
    return int(dut.o_we.value) and int(dut.u_ctrl.o_we_last.value)


@cocotb.test()
async def host_noise_while_busy(dut):
    """While a layer runs, start, the sizes and the host's read port may do anything, and the host
    may write buffer rows that the layer does not use."""
    acc = await make_accel(dut)
    d, N = dut, acc.N

    async def noise():
        while not last_write(d):
            for port in (d.start, d.host_o_re, d.host_i_we, d.host_w_we):
                port.value = int(acc.rng.integers(0, 2))
            for port in (d.cfg_m, d.cfg_kt, d.cfg_jt):
                port.value = int(acc.rng.integers(0, 9))
            d.host_o_addr.value = int(acc.rng.integers(0, acc.rows["o"]))
            d.host_i_addr.value = int(acc.rng.integers(acc.rows["i"] // 2, acc.rows["i"]))
            d.host_w_addr.value = int(acc.rng.integers(acc.rows["w"] // 2, acc.rows["w"]))
            await FallingEdge(d.clk)
        # In the next cycle busy is low, and a start would be a real one.
        for port in (d.start, d.host_o_re, d.host_i_we, d.host_w_we):
            port.value = 0

    for M in (1, acc.h + 3):
        await acc.layer(acc.rand8(M, 2 * N + 1), acc.rand8(2 * N + 1, N + 1), while_busy=noise)
    acc.report()


@cocotb.test()
async def start_again_at_once(dut):
    """start is already high when done rises: the next layer begins one cycle later."""
    acc = await make_accel(dut)
    N, M = acc.N, 2
    X, W = acc.rand8(M, N + 1), acc.rand8(N + 1, N + 1)

    async def hold_start():
        while not last_write(dut):
            await FallingEdge(dut.clk)
        dut.start.value = 1
        await FallingEdge(dut.clk)
        assert int(dut.done.value)
        await FallingEdge(dut.clk)
        assert int(dut.busy.value) and not int(dut.done.value)
        dut.start.value = 0

    await acc.load(X, W)
    await acc.go(M, *tiles(N, N + 1, N + 1))
    await hold_start()
    await acc.wait_done(layer_cycles(N, M, N + 1, N + 1, acc.double) + 100)
    assert acc.counters() == (layer_cycles(N, M, N + 1, N + 1, acc.double),
                              access_counts(N, M, N + 1, N + 1))
    assert np.array_equal(await acc.read(M, N + 1), matmul_int8(X, W))


@cocotb.test()
async def reset_in_mid_layer(dut):
    """Reset at different points of a layer, then a clean layer straight away."""
    acc = await make_accel(dut)
    N = acc.N
    X, W = acc.rand8(3, 2 * N), acc.rand8(2 * N, 2 * N)
    for busy in sorted({1, 2, N, N + 1, 2 * N, 3 * N, 4 * N, 6 * N, 8 * N}):
        await acc.load(X, W)
        await acc.go(3, 2, 2)
        for _ in range(busy):
            await FallingEdge(dut.clk)
        await acc.reset()
        assert not int(dut.busy.value) and not int(dut.done.value)
        assert acc.counters() == (0, dict(w_reads=0, i_reads=0, o_reads=0, o_writes=0))
        await acc.layer(acc.rand8(2, N + 1), acc.rand8(N + 1, N + 1))
    acc.report()


@cocotb.test()
async def empty_layer(dut):
    """A size of zero finishes at once and touches no buffer."""
    acc = await make_accel(dut)
    for sizes in ((0, 2, 2), (3, 0, 2), (3, 2, 0)):
        await acc.go(*sizes)
        await acc.wait_done(5)
        assert acc.counters() == (0, dict(w_reads=0, i_reads=0, o_reads=0, o_writes=0))
    await acc.layer(acc.rand8(3, acc.N + 1), acc.rand8(acc.N + 1, 2))
