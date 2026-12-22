"""Drives systolic_core, for test_array.py and show_array.py.

Core.step() is one clock edge. It gives the same inputs to the Verilog and to the Phase 0 cycle
model and then compares every register that leaves a PE, so a mistake is reported at the first PE
and cycle where it shows. Core.run_tiles() plays the controller (rtl/controller.v).

Inputs change on the falling clock edge and are checked on the next falling edge, like in
test_pe.py.
"""
import os
import random
import sys
from pathlib import Path

import cocotb
import numpy as np
from cocotb.clock import Clock
from cocotb.triggers import FallingEdge, Timer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "model"))
from cycle_model import BUBBLE, SystolicArray  # noqa: E402

SEED = int(os.environ.get("SEED", "1"))


def pack(values, width):
    """List of signed integers to one bus value. Entry 0 is in the lowest bits."""
    mask, bus = (1 << width) - 1, 0
    for v in reversed([int(v) for v in values]):
        bus = (bus << width) | (v & mask)
    return bus


def unpack(handle, width, n):
    """One bus value to n signed integers. Fails (ValueError) if the bus has X or Z bits."""
    bus = int(handle.value)
    vals = [(bus >> (k * width)) & ((1 << width) - 1) for k in range(n)]
    return np.array([v - (1 << width) if v >> (width - 1) else v for v in vals])


class Core:
    def __init__(self, dut):
        self.dut, self.N = dut, len(dut.x_in) // 8
        self.PSW = len(dut.sum_out) // self.N
        self.h = 3 * self.N - 2     # shortest tile that hides the whole preload
        self.rng = np.random.default_rng([SEED, self.N])
        self.coin = random.Random(SEED).random
        self.cycle = 0
        self.model = SystolicArray(self.N)
        self.pes = [[dut.u_array.row[i].col[j] for j in range(self.N)] for i in range(self.N)]
        self.wires = {}             # simulator handles, looked up once per wire name

    def grid(self, name):
        """One wire of every PE as an N x N array, for example grid("ps_o")."""
        if name not in self.wires:
            self.wires[name] = [getattr(pe, name) for row in self.pes for pe in row]
        one_bit = name.startswith("swap")
        vals = [int(h.value) if one_bit else h.value.to_signed() for h in self.wires[name]]
        return np.array(vals).reshape(self.N, self.N)

    async def start(self):
        cocotb.log.info("SEED=%d N=%d PSW=%d", SEED, self.N, self.PSW)
        assert self.PSW == self.model.PSW
        cocotb.start_soon(Clock(self.dut.clk, 10, unit="ns").start())
        await FallingEdge(self.dut.clk)
        # Everything high during reset, to show that reset wins.
        await self.step(rst=1, valid=1, swap=1, load_w=1)

    def rand8(self, shape):
        return self.rng.integers(-128, 128, shape)

    async def step(self, x=None, valid=0, swap=0, load_w=0, w=None, en=1, rst=0, tag=0, probe=None):
        """One clock edge. x and w default to random junk, so using an idle input shows up.

        probe: function called in the middle of the cycle, before the clock edge.
        Returns the row of sums if a valid one was registered by this edge, else None.
        """
        d, N = self.dut, self.N
        x = self.rand8(N) if x is None else x
        w = self.rand8(N) if w is None else w
        d.rst.value, d.en.value, d.load_w.value = rst, en, load_w
        d.valid_in.value, d.swap_in.value = valid, swap
        d.x_in.value, d.w_in.value = pack(x, 8), pack(w, 8)
        if probe:
            await Timer(1, "ns")
            probe()
        if rst:
            self.model = SystolicArray(N)
        else:
            self.model.step(x, tag if valid else BUBBLE, bool(swap), bool(load_w), w, bool(en))
        await FallingEdge(d.clk)
        self.cycle += 1
        row = self.compare()
        return row if en and not rst else None

    def compare(self):
        m, N = self.model, self.N
        for what, name, want in (("weight shadow", "w_o", m.w_shadow), ("activation", "a_o", m.a),
                                 ("swap flag", "swap_o", m.swap), ("partial sum", "ps_o", m.ps)):
            got = self.grid(name)
            if not np.array_equal(got, want):
                i, j = np.argwhere(got != want)[0]
                raise AssertionError(
                    f"after clock edge {self.cycle}: {what} of PE({i},{j}) is {got[i, j]}, the "
                    f"cycle model has {int(want[i, j])}; N={N} SEED={SEED}")
        tags, sums = m.output()
        valid, got = int(self.dut.valid_out.value), unpack(self.dut.sum_out, self.PSW, N)
        assert valid == (tags[N - 1] != BUBBLE), (
            f"after clock edge {self.cycle}: valid_out = {valid}; N={N} SEED={SEED}")
        assert np.array_equal(got, sums), (
            f"after clock edge {self.cycle}: sum_out = {got}, the cycle model has {sums}; "
            f"N={N} SEED={SEED}")
        return got if valid else None

    async def run_tiles(self, tiles, preload_shift=0, gaps=0.0, stalls=0.0, probe=None):
        """Stream (X, W) tiles back to back on the schedule of the spec.

        preload_shift  moves every preload after the first (-1 is one cycle too early)
        gaps           chance of an invalid cycle before each vector inside a tile
        stalls         chance, per cycle, of inserting a cycle with en low
        probe          called in every cycle with (cycle, vector number or BUBBLE, w_in or None)

        Returns (outputs, cycles, starts): one M x N array per tile, the cycles from the first
        weight load to the last row of sums, and the cycle of each tile's first vector.
        Cycles with en low are not counted.
        """
        N, loads, vectors, starts = self.N, {}, {}, []
        s, preload = N, 0
        for t, (X, W) in enumerate(tiles):
            for r in range(N):
                loads[preload + r] = W[N - 1 - r]       # the bottom row goes in first
            c = s
            for m, x in enumerate(X):
                while m and self.coin() < gaps:
                    c += 1
                vectors[c] = (x, t, m)
                c += 1
            starts.append(s)
            preload = s + 2 * N - 2 + preload_shift
            s = max(c, s + 3 * N - 2)

        due = [(c, t, m) for c, (_, t, m) in sorted(vectors.items())]
        number = {c: n for n, c in enumerate(sorted(vectors))}
        out = [np.zeros((len(X), N), np.int64) for X, _ in tiles]
        got, end = 0, max(vectors) + 4 * N + 4          # some extra cycles, to catch extra rows
        last = None                                     # cycle count at the latest row
        for c in range(end):
            while self.coin() < stalls:
                await self.step(en=0, valid=int(self.coin() < 0.5), swap=int(self.coin() < 0.5))
            x, _, m = vectors.get(c, (None, None, None))
            tag = number.get(c, BUBBLE)
            row = await self.step(
                x, valid=int(c in vectors), swap=int(m == 0), load_w=int(c in loads),
                w=loads.get(c), tag=tag, probe=probe and (lambda: probe(c, tag, loads.get(c))))
            if row is not None:
                assert got < len(due), f"extra row of sums in cycle {c}"
                sent, t, m = due[got]
                assert c - sent == 2 * N - 2, (
                    f"tile {t} vector {m}: sums registered at the end of cycle {c}, "
                    f"expected {sent + 2 * N - 2}")
                out[t][m] = row
                got, last = got + 1, c + 1
        assert got == len(due), f"only {got} of {len(due)} rows of sums arrived"
        return out, last, starts


async def make_core(dut):
    core = Core(dut)
    await core.start()
    return core
