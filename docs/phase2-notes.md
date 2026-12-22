# Phase 2 notes: the array, skew and de-skew

## Run it

```text
cd tb
make -j4             # everything: lint, PE tests, array tests (N = 16 is the slow one, about a minute)
make array-3         # array tests for N = 3 only, a few seconds
make show            # prints the 3 x 3 Verilog array cycle by cycle
gtkwave sim_build/show/systolic_core.fst show.gtkw    # the same run as waveforms (after make show)
```

`docs/phase2-printout.txt` and `docs/phase2-waveform.png` hold the output of `make show`.

## Files

| File | What it is |
| --- | --- |
| `rtl/systolic_array.v` | The N x N grid of PEs |
| `rtl/input_skew.v` | Delays row i by i cycles, activation and swap flag together |
| `rtl/output_deskew.v` | Delays column j by N - 1 - j cycles |
| `rtl/delay_line.v` | Shift register of D stages, D = 0 is a wire. Used by the three files above |
| `rtl/systolic_core.v` | Skew + array + de-skew. This is what the tests drive and Phase 3 will use |
| `tb/test_array.py` | The tests |
| `tb/array_driver.py` | Plays the controller, and compares every PE with the Phase 0 cycle model |
| `tb/show_array.py`, `tb/show.gtkw` | `make show` and its waveform view |
| `tb/array.mk` | cocotb settings for one run |

`delay_line.v`, `systolic_core.v` and the helper files in `tb/` are not in the spec's layout.

## Reading `make show`

It uses the matrices of `python model/cycle_model.py b2b`, so the two printouts can be compared.
Follow A0 = [1, 2, 3]:

- It enters row 0 in cycle 3, row 1 in cycle 4 and row 2 in cycle 5. That is the input skew.
- Column 0 finishes in cycle 5 (30), column 1 in cycle 6 (36), column 2 in cycle 7 (-12). The
  de-skew holds the first two back, and [30, 36, -12] leaves as one row.
- Tile B's weights load in cycles 7 to 9 while tile A is still streaming. A `*` marks the swap flag:
  B0 meets it in PE(0,0) in cycle 10 and in PE(2,2) in cycle 14.

In the waveform the inputs hold random values whenever `valid_in` is low. The tests do this on
purpose, so that using an idle input would give a wrong result. Look at the sums only while
`valid_out` is high.

## Design choices

- **Timing.** A vector's sums are registered 2N - 1 clock edges after it enters. One tile takes
  M + 3N - 2 cycles, from the first weight row to the last row of sums, as the spec says.
- **One valid bit.** Valid is needed only where sums leave, so it follows the bottom row to the last
  column (2N - 1 registers) instead of passing through every PE.
- **`en` low freezes everything except weight loading.** The controller should keep `en` high and
  send `valid_in` = 0 when it has nothing to send. While `en` is low `valid_out` holds its value, so
  a row counts only when both are high.
- **PSW** defaults to 2 x DW + $clog2(N), so setting N is enough.
- **Generate-block wires instead of one wide bus.** The first version connected the PEs through
  buses as wide as the whole grid. It was correct, but Icarus took 264 s for the N = 8 tests.
  With a separate wire per PE the same tests take 10 s. Keep this in mind in Phase 3.

## Tests

Each runs at N = 1, 2, 3, 4, 8 and 16. Results are compared with `matmul_int8`, and all four outputs
of every PE are compared with the cycle model after every clock edge.

| Test | Covers |
| --- | --- |
| single_tiles | M = 1 to 50, exact result and exactly M + 3N - 2 cycles |
| back_to_back_tiles | Different weights per tile, M below, at and above 3N - 2, preload at s + 2N - 2 |
| extreme_values | -128 and 127 in every position, including the largest possible sum |
| preload_one_cycle_early_breaks_one_pe | One cycle earlier, only PE(N-1,N-1) goes wrong. Not possible at N = 1 |
| gaps_and_stalls | Invalid cycles inside a tile and cycles with `en` low |
| reset_in_mid_tile | Reset after 1 to 4N + 1 cycles, then a clean tile straight away |
| random_control_and_data | 2,000 cycles with every input random |

To check the tests themselves, 19 bugs were put into copies of the Verilog one at a time: skew or
de-skew off by one, reversed or missing, swap flag not skewed, weights chained wrongly, sum one bit
too narrow, missing reset, and similar. The N = 3 tests failed for all 19.

## Synthesis check

Yosys builds the core at N = 1, 3 and 8 with no latches. At N = 8 it keeps 3,425 of the 3,615
flip-flops written: it removes the unused outputs of the last column, merges identical copies of the
swap flag, and drops spare sign bits in the first two or three rows. Area comes in Phase 5.

`iverilog -g2005 -Wall` and `verilator --lint-only -Wall` give no warnings.
