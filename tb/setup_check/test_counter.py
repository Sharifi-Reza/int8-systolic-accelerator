"""Toolchain check: one cocotb test on the 4-bit counter."""
import cocotb
from cocotb.clock import Clock
from cocotb.triggers import FallingEdge


@cocotb.test()
async def counts_wraps_and_holds(dut):
    dut.rst.value = 1
    dut.en.value = 0
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    await FallingEdge(dut.clk)
    await FallingEdge(dut.clk)
    assert dut.count.value == 0

    dut.rst.value = 0
    dut.en.value = 1
    for i in range(1, 21):  # 20 counts, so the 15 -> 0 wrap is covered
        await FallingEdge(dut.clk)
        assert dut.count.value == i % 16, f"after {i} enabled edges"

    dut.en.value = 0
    for _ in range(3):
        await FallingEdge(dut.clk)
        assert dut.count.value == 20 % 16
