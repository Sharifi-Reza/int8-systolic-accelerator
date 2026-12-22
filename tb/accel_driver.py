"""Plays the host for accel_top: loads the buffers, starts a layer, reads sums and counters.

Used by every test and demo of the top level. Inputs change
on the falling clock edge, like in the other tests.
"""
import os
import sys
from pathlib import Path

import cocotb
import numpy as np
from cocotb.clock import Clock
from cocotb.triggers import ClockCycles, FallingEdge, First, RisingEdge

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "model"))
from analytical import access_counts, layer_cycles, tiles  # noqa: E402
from array_driver import SEED, pack, unpack  # noqa: E402
from golden import matmul_int8  # noqa: E402

COUNTERS = ("w_reads", "i_reads", "o_reads", "o_writes")


class Accel:
    def __init__(self, dut):
        self.dut = dut
        self.N = len(dut.host_i_data) // 8
        self.AW = len(dut.host_o_data) // self.N
        self.double = os.environ.get("DOUBLE_BUF", "1") != "0"
        self.rows = {b: 1 << len(getattr(dut, f"host_{b}_addr")) for b in "iwo"}
        self.rng = np.random.default_rng([SEED, self.N, int(self.double)])
        self.h = 3 * self.N - 2         # shortest batch that hides the whole preload
        self.layers = self.macs = 0

    async def start(self):
        d = self.dut
        cocotb.log.info("SEED=%d N=%d DOUBLE_BUF=%d", SEED, self.N, self.double)
        for name in ("host_i_we", "host_w_we", "host_o_re", "start"):
            getattr(d, name).value = 0
        for name in ("host_i_addr", "host_w_addr", "host_o_addr", "host_i_data", "host_w_data",
                     "cfg_m", "cfg_kt", "cfg_jt"):
            getattr(d, name).value = 0
        cocotb.start_soon(Clock(d.clk, 10, unit="ns").start())
        await self.reset()

    async def reset(self):
        self.dut.rst.value = 1
        await FallingEdge(self.dut.clk)
        await FallingEdge(self.dut.clk)
        self.dut.rst.value = 0

    def rand8(self, *shape):
        return self.rng.integers(-128, 128, shape)

    def fits(self, M, K, J):
        kt, jt = tiles(self.N, K, J)
        return (M * kt <= self.rows["i"] and self.N * kt * jt <= self.rows["w"]
                and M * jt <= self.rows["o"])

    async def _write(self, buf, rows):
        d = self.dut
        we, addr, data = (getattr(d, f"host_{buf}_{s}") for s in ("we", "addr", "data"))
        we.value = 1
        for a, row in enumerate(rows):
            addr.value, data.value = a, pack(row, 8)
            await FallingEdge(d.clk)
        we.value = 0

    async def load(self, X, W):
        """Write X and W, zero-padded, in the row order described in accel_top.v."""
        N, (M, K), J = self.N, X.shape, W.shape[1]
        assert self.fits(M, K, J), f"M={M} K={K} J={J} does not fit the buffers"
        kt, jt = tiles(N, K, J)
        Xp = np.pad(X, ((0, 0), (0, kt * N - K)))
        Wp = np.pad(W, ((0, kt * N - K), (0, jt * N - J)))
        await self._write("i", [Xp[m, a * N:a * N + N] for a in range(kt) for m in range(M)])
        await self._write("w", [Wp[r, b * N:b * N + N] for b in range(jt) for r in range(kt * N)])

    async def go(self, M, kt, jt):
        """Pulse start. Returns in the first busy cycle."""
        d = self.dut
        d.cfg_m.value, d.cfg_kt.value, d.cfg_jt.value, d.start.value = M, kt, jt, 1
        await FallingEdge(d.clk)
        d.start.value = 0

    async def wait_done(self, limit):
        d = self.dut
        if not int(d.done.value):
            await First(RisingEdge(d.done), ClockCycles(d.clk, limit))
            await FallingEdge(d.clk)
        assert int(d.done.value) and not int(d.busy.value), f"no done after {limit} cycles"

    async def read(self, M, J):
        """Read the M x J result, and check that the padded columns are zero."""
        d, N = self.dut, self.N
        jt = -(-J // N)
        Y = np.zeros((M, jt * N), np.int64)
        d.host_o_re.value = 1
        for b in range(jt):
            for m in range(M):
                d.host_o_addr.value = b * M + m
                await FallingEdge(d.clk)
                Y[m, b * N:b * N + N] = unpack(d.host_o_data, self.AW, N)
        d.host_o_re.value = 0
        assert not Y[:, J:].any(), "padded output columns are not zero"
        return Y[:, :J]

    def counters(self):
        d = self.dut
        return int(d.cnt_cycles.value), {c: int(getattr(d, f"cnt_{c}").value) for c in COUNTERS}

    async def layer(self, X, W, while_busy=None):
        """Run one layer and check sums, cycles and access counts. Returns (Y, cycles, counts).

        while_busy: coroutine function that runs beside the layer and is cancelled at the end.
        """
        (M, K), J = X.shape, W.shape[1]
        what = f"M={M} K={K} J={J} N={self.N} DOUBLE_BUF={int(self.double)} SEED={SEED}"
        want_cycles = layer_cycles(self.N, M, K, J, self.double)
        await self.load(X, W)
        await self.go(M, *tiles(self.N, K, J))
        task = cocotb.start_soon(while_busy()) if while_busy else None
        await self.wait_done(want_cycles + 100)
        if task:
            task.cancel()
        cycles, counts = self.counters()
        Y = await self.read(M, J)
        want = matmul_int8(X, W)
        if not np.array_equal(Y, want):
            m, j = np.argwhere(Y != want)[0]
            raise AssertionError(f"y[{m}][{j}] is {Y[m, j]}, expected {want[m, j]}, "
                                 f"{np.sum(Y != want)} of {Y.size} sums wrong; {what}")
        assert cycles == want_cycles, f"{cycles} cycles, expected {want_cycles}; {what}"
        want_counts = access_counts(self.N, M, K, J)
        assert counts == want_counts, f"accesses {counts}, expected {want_counts}; {what}"
        assert self.counters() == (cycles, counts), f"host reads were counted; {what}"
        self.layers += 1
        self.macs += M * K * J
        return Y, cycles, counts

    def report(self):
        cocotb.log.info("%d layers, %d MACs, all sums, cycles and access counts exact",
                        self.layers, self.macs)


async def make_accel(dut):
    acc = Accel(dut)
    await acc.start()
    return acc
