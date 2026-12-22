"""Prints one small layer on the whole accelerator, one line per cycle. Run with `make show-top`.

N = 3, M = 4, K = 5, J = 4, so W needs 2 x 2 tiles with zero padding, and M is shorter than
3N - 2 = 7, so the array gets invalid cycles while the next weights finish loading. Every value is
read from the Verilog simulation.
"""
import cocotb
import numpy as np
from cocotb.triggers import FallingEdge

from accel_driver import make_accel
from array_driver import unpack
from golden import matmul_int8

STATES = ["IDLE", "LOAD_FIRST", "STREAM", "DRAIN", "DONE"]
X = np.array([[1, 2, 3, 4, 5], [6, 7, 8, 9, 10], [-1, 0, 1, 0, -1], [2, -2, 2, -2, 2]])
W = np.array([[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [-1, -2, -3, -4], [-5, -6, -7, -8]])


@cocotb.test()
async def show(dut):
    acc = await make_accel(dut)
    d, N, M = dut, acc.N, len(X)
    KT = 2
    print(f"\nX = {X.tolist()}\nW = {W.tolist()}\n"
          "Tile (kt, jt) holds rows 3kt.. and columns 3jt.. of W. Rows are buffer addresses.\n"
          "'reads' happen in this cycle, and their data enters the array in the next one.\n"
          "'swap' marks the first vector of a tile. '-' under 'array gets' is an invalid cycle.\n")
    line = "{:>5}  {:<10}  {:<21}  {:<17}  {:<14}  {:<10}  {}"
    print(line.format("cycle", "state", "reads weight row", "reads input row", "array gets",
                      "reads sums", "writes sums"))

    async def trace():
        cycle, w_seen, x_seen, sent = 0, 0, 0, None
        while True:
            w = x = o = wr = ""
            if int(d.w_re.value):
                tile, w_seen = w_seen // N, w_seen + 1
                a = int(d.w_raddr.value)
                w = f"{a:>2} (tile {tile % KT},{tile // KT} row {a % N})"
            got, sent = sent, None
            if int(d.i_re.value):
                tile, x_seen = x_seen // M, x_seen + 1
                a = int(d.i_raddr.value)
                sent = f"x{a % M} part {tile % KT}"
                x = f"{a:>2} ({sent})"
            assert bool(got) == bool(int(d.valid_in.value))
            g = (got + (" swap" if int(d.swap_in.value) else "")) if got else "-"
            if int(d.o_re.value):
                o = f"row {int(d.o_raddr.value)}"
            if int(d.o_we.value):
                how = "add to   " if int(d.o_acc.value) else "overwrite"
                wr = f"{how} row {int(d.o_waddr.value)} = {unpack(d.o_wdata, 32, N).tolist()}"
            state = STATES[int(d.u_ctrl.state.value)]
            print(line.format(cycle, state, w, x, g, o, wr).rstrip())
            cycle += 1
            await FallingEdge(d.clk)
            if int(d.done.value):
                return

    Y, cycles, counts = await acc.layer(X, W, while_busy=trace)
    print(f"\nY from the accelerator = {Y.tolist()}")
    print("equals matmul_int8:", np.array_equal(Y, matmul_int8(X, W)))
    print(f"cycles = {cycles}, (T-1) max(M, 3N-2) + M + 3N - 2 + 3 = {3 * 7 + 4 + 7 + 3}")
    print("buffer rows:", ", ".join(f"{k} {v}" for k, v in counts.items()), "\n")
