"""PE unit tests (Phase 1). Run with `make pe` in tb/.

Inputs change on the falling clock edge and outputs are checked on the next
falling edge, so every check is one rising edge after its inputs.
"""
import os
import random
import sys
from pathlib import Path

import cocotb
import numpy as np
from cocotb.clock import Clock
from cocotb.triggers import FallingEdge

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "model"))
from cycle_model import run_tiles  # noqa: E402

SEED = int(os.environ.get("SEED", "1"))


class PE:
    """Drives the DUT and checks every output on every cycle against plain Python integers."""

    def __init__(self, dut):
        self.dut = dut
        self.DW, self.PSW = len(dut.a_in), len(dut.ps_in)
        self.lo, self.hi = -(1 << (self.DW - 1)), (1 << (self.DW - 1)) - 1
        self.ps_lo, self.ps_hi = -(1 << (self.PSW - 1)), (1 << (self.PSW - 1)) - 1
        self.rng = random.Random(SEED)
        self.cycle = 0
        self.clear()

    def clear(self):
        self.shadow = self.active = self.a = self.ps = self.swap = 0

    async def start(self):
        cocotb.log.info("SEED=%d DW=%d PSW=%d", SEED, self.DW, self.PSW)
        cocotb.start_soon(Clock(self.dut.clk, 10, unit="ns").start())
        await FallingEdge(self.dut.clk)
        await self.step(rst=1, en=1, load_w=1, w_in=self.hi, a_in=self.lo, swap_in=1, ps_in=1)

    async def step(self, a_in=0, ps_in=0, swap_in=0, load_w=0, w_in=0, en=1, rst=0):
        """One clock edge, then check all four outputs. Returns ps_out."""
        d = self.dut
        d.rst.value, d.en.value, d.load_w.value, d.swap_in.value = rst, en, load_w, swap_in
        d.a_in.value, d.w_in.value, d.ps_in.value = a_in, w_in, ps_in

        w = self.shadow if swap_in else self.active  # shadow value from before the edge
        if rst:
            self.clear()
        else:
            if en:
                self.ps, self.active, self.a, self.swap = ps_in + a_in * w, w, a_in, swap_in
                assert self.ps_lo <= self.ps <= self.ps_hi, "bad stimulus: sum does not fit PSW"
            if load_w:
                self.shadow = w_in

        await FallingEdge(d.clk)
        self.cycle += 1
        got = (d.ps_out.value.to_signed(), d.a_out.value.to_signed(),
               int(d.swap_out.value), d.w_out.value.to_signed())
        want = (self.ps, self.a, self.swap, self.shadow)
        assert got == want, (
            f"cycle {self.cycle}: (ps_out, a_out, swap_out, w_out) = {got}, expected {want}; "
            f"inputs a={a_in} w={w} ps={ps_in} swap={swap_in} load_w={load_w} w_in={w_in} "
            f"en={en} rst={rst}; SEED={SEED}")
        return got[0]

    async def set_weight(self, w):
        """Load w and swap it in, so that w_active == w."""
        await self.step(load_w=1, w_in=w)
        await self.step(swap_in=1)

    def rand_dw(self):
        """INT8 value, with the extremes and zero picked more often than chance."""
        if self.rng.random() < 0.2:
            return self.rng.choice([self.lo, self.lo + 1, -1, 0, 1, self.hi])
        return self.rng.randint(self.lo, self.hi)

    def rand_ps(self, product):
        """Any partial sum for which ps + product still fits in PSW bits."""
        lo, hi = max(self.ps_lo, self.ps_lo - product), min(self.ps_hi, self.ps_hi - product)
        return self.rng.choice([lo, hi]) if self.rng.random() < 0.1 else self.rng.randint(lo, hi)


async def make_pe(dut):
    pe = PE(dut)
    await pe.start()
    return pe


@cocotb.test()
async def reset_clears_every_register(dut):
    """Also shows reset wins over en and load_w: start() holds both high during reset."""
    pe = await make_pe(dut)
    await pe.set_weight(pe.lo)
    await pe.step(a_in=pe.lo, ps_in=-1, swap_in=1, load_w=1, w_in=pe.hi)
    await pe.step(rst=1, en=1, load_w=1, w_in=pe.hi, a_in=pe.hi, swap_in=1, ps_in=5)
    assert await pe.step(a_in=pe.hi) == 0, "w_active survived reset"
    assert await pe.step(a_in=pe.hi, swap_in=1) == 0, "w_shadow survived reset"


@cocotb.test()
async def corner_values(dut):
    """All pairs of extreme operands, each with partial sums from both ends of the range."""
    pe = await make_pe(dut)
    edge = [pe.lo, pe.lo + 1, -1, 0, 1, pe.hi]  # includes -128 x -128 and -128 x 127
    for w in edge:
        await pe.set_weight(w)
        for a in edge:
            p = a * w
            for ps in {0, -1, 1, max(pe.ps_lo, pe.ps_lo - p), min(pe.ps_hi, pe.ps_hi - p)}:
                assert await pe.step(a_in=a, ps_in=ps) == ps + p


@cocotb.test()
async def random_triples(dut):
    """1,000 random (a, w, ps), a new weight every time."""
    pe = await make_pe(dut)
    for _ in range(1000):
        a, w = pe.rand_dw(), pe.rand_dw()
        ps = pe.rand_ps(a * w)
        await pe.step(load_w=1, w_in=w)
        assert await pe.step(a_in=a, ps_in=ps, swap_in=1) == ps + a * w


@cocotb.test()
async def swap_in_mid_stream(dut):
    """The flagged vector uses the new weight; the one before it still uses the old one."""
    pe = await make_pe(dut)
    await pe.set_weight(3)
    assert await pe.step(a_in=10, load_w=1, w_in=-5) == 30   # loading does not disturb the stream
    assert await pe.step(a_in=11) == 33
    assert await pe.step(a_in=12, swap_in=1) == -60          # new weight, same cycle as the flag
    assert await pe.step(a_in=13) == -65                     # and it stays
    # Load and swap in one cycle: the swap takes the shadow from before the edge.
    await pe.step(a_in=1, load_w=1, w_in=7)
    assert await pe.step(a_in=1, swap_in=1, load_w=1, w_in=9) == 7
    assert await pe.step(a_in=1) == 7
    assert await pe.step(a_in=1, swap_in=1) == 9


@cocotb.test()
async def enable_low_holds_but_still_loads(dut):
    """en = 0 freezes a, ps, swap and the active weight. The shadow register still loads."""
    pe = await make_pe(dut)
    await pe.set_weight(4)
    await pe.step(a_in=5, ps_in=100, swap_in=1)
    for w in (-7, 8, 9):
        held = await pe.step(a_in=99, ps_in=-50, swap_in=1, en=0, load_w=1, w_in=w)
        assert held == 120
    assert await pe.step(a_in=2) == 8                # active weight is still 4
    assert await pe.step(a_in=2, swap_in=1) == 18    # last loaded weight, 9


@cocotb.test()
async def random_control_and_data(dut):
    """5,000 cycles with every input random, including en, load_w, swap_in and rst."""
    pe = await make_pe(dut)
    r = pe.rng
    for _ in range(5000):
        a, swap = pe.rand_dw(), int(r.random() < 0.2)
        w = pe.shadow if swap else pe.active
        await pe.step(a_in=a, ps_in=pe.rand_ps(a * w), swap_in=swap, load_w=int(r.random() < 0.4),
                      w_in=pe.rand_dw(), en=int(r.random() < 0.8), rst=int(r.random() < 0.01))


@cocotb.test()
async def replays_every_pe_of_the_cycle_model(dut):
    """Feed the PE what each PE of the Phase 0 array saw, and expect the same registers.

    Two back-to-back tiles, so each PE sees a preload and a swap while streaming.
    """
    pe = await make_pe(dut)
    if pe.DW != 8:
        cocotb.log.info("skipped: the cycle model is INT8 only")
        return
    N = min(4, 1 << (pe.PSW - 16))
    rng = np.random.default_rng(SEED)
    M = 3 * N + 2
    tiles = [(rng.integers(-128, 128, (M, N)), rng.integers(-128, 128, (N, N))) for _ in range(2)]
    trace = run_tiles(tiles, trace=True).trace
    for i in range(N):
        for j in range(N):
            await pe.step(rst=1)
            for t in trace:
                assert pe.shadow == t["shadow"][i, j], "weight chain differs from the model"
                w_in = 0
                if t["load_w"]:
                    w_in = int(t["w_in"][j] if i == 0 else t["shadow"][i - 1, j])
                ps = await pe.step(a_in=int(t["a"][i, j]), ps_in=int(t["ps_in"][i, j]),
                                   swap_in=int(t["swap"][i, j]), load_w=int(t["load_w"]),
                                   w_in=w_in, en=int(t["en"]))
                assert ps == t["ps_out"][i, j], f"PE({i},{j}) cycle {t['cycle']}"


@cocotb.test()
async def every_product(dut):
    """All 2^DW x 2^DW operand pairs (65,536 for INT8), preloading each weight while streaming."""
    pe = await make_pe(dut)
    weights = list(range(pe.lo, pe.hi + 1))
    await pe.step(load_w=1, w_in=weights[0])
    for n, w in enumerate(weights):
        nxt = weights[n + 1] if n + 1 < len(weights) else 0
        for a in range(pe.lo, pe.hi + 1):
            ps = await pe.step(a_in=a, swap_in=int(a == pe.lo), load_w=int(a == pe.hi), w_in=nxt)
            assert ps == a * w
