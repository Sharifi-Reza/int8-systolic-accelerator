# Phase 0 notes

## Run it

```text
python -m venv .venv && . .venv/bin/activate
pip install numpy pytest cocotb yowasp-yosys

python -m pytest model/test_model.py -s     # SEED=<n> to change the seed
python model/cycle_model.py                 # or: grid | b2b | early

cd tb/setup_check
make                                        # cocotb + Icarus, writes sim_build/counter.fst
make synth LIB=/path/to/NangateOpenCellLibrary_typical.lib
```

The liberty file is not copied here because its header restricts redistribution. Get it from
`flow/platforms/nangate45/lib/` in OpenROAD-flow-scripts. Do not keep it under `/tmp`: `yowasp-yosys` runs in a sandbox with its own
`/tmp` and reports the file as not found.

## What a cycle number means

Cycle 0 is the first weight-load cycle. A tile's first vector enters PE(0,0) in cycle s, and
s = N for the first tile. Vector m reaches PE(i,j) in cycle s + m + i + j. The last PE computes in
cycle s + (M-1) + (2N-2), so the last sum is registered after M + 3N - 2 clock edges.

## Following x0 = [1, 2, 3] through the N = 3 grid

W = [[1,2,3],[4,5,6],[7,8,-9]], s = 3. These are the values printed by `cycle_model.py grid`.

| Column | Row 0 | Row 1 | Row 2 | Result |
| --- | --- | --- | --- | --- |
| 0 | cycle 3: 0 + 1x1 = 1 | cycle 4: 1 + 2x4 = 9 | cycle 5: 9 + 3x7 = 30 | 30 |
| 1 | cycle 4: 0 + 1x2 = 2 | cycle 5: 2 + 2x5 = 12 | cycle 6: 12 + 3x8 = 36 | 36 |
| 2 | cycle 5: 0 + 1x3 = 3 | cycle 6: 3 + 2x6 = 15 | cycle 7: 15 + 3x(-9) = -12 | -12 |

The columns finish in cycles 5, 6 and 7. The de-skew delays them by 2, 1 and 0 cycles, so
[30, 36, -12] comes out as one row.

## The two ends of the preload window

- **Preload at s + 2N - 3 (one early).** Only PE(N-1,N-1) is wrong, for every vector of the
  *current* tile. It gets W[N-2][N-1] of its own tile, because the weight chain has shifted by one
  row. It does not get a weight of the next tile. In the demo that is 6 instead of -9, so column 2
  is off by 15 * x[m][2]. The next tile is correct.
- **Next tile at s + 3N - 3 (one early).** Only PE(0,0) of the *next* tile is wrong. It gets
  W[1][0], because the last weight row has not arrived.

## Points in the spec to settle

1. **"Hold the array" (Phase 3, step 4).** For M < 3N - 2 the array must keep `en` high and
   receive bubbles (valid = 0). If `en` is dropped while waiting, the swap flag and the last
   vectors stop too, and the preload overwrites shadow weights still in use. The model shows wrong
   results in that case (`test_waiting_must_send_bubbles_not_drop_en`).
2. **What M + 3N - 2 includes.** It ends when the last sum is in the array's output register.
   Writing it to the output buffer comes after that, so in RTL it belongs to the overhead c,
   together with the buffer read latency.
3. **"First 8 cycles" (Phase 0, step 5)** does not say from where. The demo prints the 3 load cycles
   and then 8 streaming cycles, which is all of an M = 4 tile.
4. **Verilog-2005 is not enforced by the simulator.** cocotb's Icarus makefile compiles with
   `-g2012`. Add `iverilog -g2005 -Wall -t null rtl/*.v` as a separate check.
5. **N = 1 has no early-preload case.** 2N - 2 = 0, so there is no "one cycle early" case;
   the early-preload test covers N >= 2.

The spec's worked example, prediction table and batch-size table were recomputed from its formulas
and all agree.

## Files not in the spec's layout

`model/test_model.py` (Phase 0 tests) and `tb/setup_check/` (the counter).
