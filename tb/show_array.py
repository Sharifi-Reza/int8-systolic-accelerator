"""Prints the 3 x 3 Verilog array cycle by cycle. Run with `make show` in tb/.

Same matrices and same layout as `python model/cycle_model.py b2b`, but every number is read from
the Verilog simulation. Only the vector names (A0, B1, ...) come from the cycle model.
"""
import cocotb
import numpy as np

from array_driver import make_core
from cycle_model import BUBBLE, LEGEND, W_DEMO, W_DEMO2, X_DEMO, format_grid
from golden import matmul_int8


@cocotb.test()
async def show(dut):
    core = await make_core(dut)
    N, M = core.N, core.h
    assert N == 3, "the demo matrices are 3 x 3"
    X = np.resize(X_DEMO, (M, N))
    names = [f"A{m}" for m in range(M)] + [f"B{m}" for m in range(M)]
    print(f"\nTwo tiles, A then B, on the Verilog array.\nX = {X.tolist()}  (both tiles)\n"
          f"W of A = {W_DEMO.tolist()}\nW of B = {W_DEMO2.tolist()}\n{LEGEND}\n")

    def probe(cycle, tag, w_row):
        m = core.model
        if tag == BUBBLE and w_row is None and (m.tag == BUBBLE).all():
            return                  # nothing in the array
        # Vector entering each PE: the left neighbour's, or the skew's for column 0.
        left = [tag if i == 0 else m.sk_tag[i - 1, i] for i in range(N)]
        a, ps_in = core.grid("a_i"), core.grid("ps_i")
        w = np.array([[pe.u_pe.w.value.to_signed() for pe in row] for row in core.pes])
        print(format_grid(dict(
            cycle=cycle, load_w=w_row is not None, w_in=w_row, a=a, w=w, ps_in=ps_in,
            ps_out=ps_in + a * w, tag=np.column_stack([left, m.tag[:, :-1]]),
            swap=core.grid("swap_i"), shadow=core.grid("w_o")), names), "\n")

    out, cycles, _ = await core.run_tiles([(X, W_DEMO), (X, W_DEMO2)], probe=probe)
    for name, W, Y in zip("AB", (W_DEMO, W_DEMO2), out):
        print(f"tile {name} from the Verilog array = {Y.tolist()}")
        print(f"tile {name} equals matmul_int8:", np.array_equal(Y, matmul_int8(X, W)))
        assert np.array_equal(Y, matmul_int8(X, W))
    print(f"cycles = {cycles}, max(M, 3N-2) + M + 3N - 2 = {M + M + 3 * N - 2}\n")
