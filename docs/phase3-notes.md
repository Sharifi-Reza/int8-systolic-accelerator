# Phase 3 notes: buffers, controller and top level

## Run it

```text
cd tb
make -j4             # everything, one to two minutes; the last line adds up all simulations
make top-3           # accelerator tests for N = 3 only, a few seconds
make top1-3          # the same without double buffering
make show-top        # prints one small layer on the accelerator, one line per cycle
gtkwave sim_build/show_top/accel_top.fst show_top.gtkw    # the same run as waveforms (after make show-top)
```

`docs/phase3-printout.txt` and `docs/phase3-waveform.png` hold the output of `make show-top`.

## Files

| File | What it is |
| --- | --- |
| `rtl/accel_top.v` | Three buffers, controller, array and accumulator. Its header explains how the host uses it |
| `rtl/controller.v` | FSM, tile loop, buffer addresses, cycle and access counters |
| `rtl/buffer_1r1w.v` | One buffer: one read port, one write port, data one cycle after the read |
| `model/analytical.py` | The spec's formulas for cycles, accesses and utilization |
| `tb/test_tiling.py` | The tests |
| `tb/accel_driver.py` | Plays the host. Phase 4 can use it as it is |
| `tb/show_accel.py`, `tb/show_top.gtkw` | `make show-top` and its waveform view |
| `tb/top.mk`, `tb/summary.py` | cocotb settings for one run; the final summary line |

The spec puts everything in `accel_top.v`. The controller and the buffer have their own files
because the spec also asks for one module per file.

## Reading `make show-top`

N = 3, M = 4, K = 5, J = 4, so W is cut into 2 x 2 tiles with zero padding.

- Cycles 0 to 2 load tile (0,0), bottom row first. Its vectors are read in cycles 3 to 6.
- Tile (1,0) preloads in cycles 7 to 9: 2N - 2 = 4 cycles after the first vector was read. M = 4 is
  shorter than 3N - 2 = 7, so the array gets three invalid cycles (`-`) before the next tile.
- The first K-tile overwrites rows 0 to 3 of the output buffer. The second one reads each row and
  adds to it one cycle later.
- Tiles (0,1) and (1,1) do the same for output column 3, in rows 4 to 7. Columns 4 and 5 are padding.

In the waveform, `cnt_cycles` is the cycle number of the printout.

## Timing

One layer with T tiles takes, from the first busy cycle to the last write into the output buffer:

```text
double buffering on    (T - 1) max(M, 3N - 2) + M + 3N - 2 + 3
double buffering off   T (M + 3N - 2) + 3
```

Every layer in the tests takes exactly this many cycles. The overhead c = 3 is one cycle for the
first weight read, one for reading the old output row and one for writing the new one.

**Difference from the spec.** The spec's formula without double buffering is T (M + 3N - 2 + c), with c
paid by every tile. Here the buffer latency overlaps with the next tile, so c is paid once per layer.

The spec's worked example (N = 8, M = 100), measured:

| Layer | Double buffering | Spec, c = 0 | Measured | Utilization |
| --- | --- | --- | --- | --- |
| 196 -> 64 | on | 20,022 | 20,025 | 97.9% |
| 196 -> 64 | off | 24,400 | 24,403 | 80.3% |
| 64 -> 10 | on | 1,622 | 1,625 | 61.5% |
| 64 -> 10 | off | 1,952 | 1,955 | 51.2% |

The access counters equal the spec's table for both layers.

## Design choices

- **Waiting when M < 3N - 2.** The array keeps running and gets invalid cycles. The spec says "hold
  the array", but Phase 0 showed that stopping it gives wrong sums: the swap flag stops too, and the
  preload overwrites weights still in use. One of the bugs listed below does exactly this, and the
  tests fail. The spec file is unchanged.
- **The host pads.** It writes zeros up to multiples of N and gives the sizes as M, ceil(K/N) and
  ceil(J/N), so the hardware needs no divider. `accel_driver.py` does this.
- **No size check in hardware.** The host must make sure the layer fits the buffers.
  `accel_driver.py` checks it. A size of zero finishes at once.
- **Double buffering off** (`DOUBLE_BUF` = 0) keeps the same PEs and only delays each weight load
  until the previous tile's last vector has left PE(N-1,N-1). It gives the cycles of an array with
  one weight register, not its smaller area.
- **N = 1 and M = 1** (the spec's pitfall): the new sum is forwarded when a row is read in the cycle
  in which it is written. That logic exists only at N = 1. For N >= 2 the same row is read again
  after 4 cycles at the earliest.
- **`done`** stays high until the next `start`. The output buffer can be read only while `busy` is low.

## Tests

Each runs at N = 1, 2, 3, 4, 8 and 16, with and without double buffering. Every layer is checked for
exact sums, exact cycles and exact access counts. Buffers are never cleared between layers, so
leftovers would show.

| Test | Covers |
| --- | --- |
| small_sizes | K and J around one and two tiles, M below, at and above 3N - 2 |
| random_sizes | Random (M, K, J), up to 5 x 4 tiles |
| one_vector_many_tiles | M = 1 and 2 with 12 K-tiles |
| extreme_values | All -128 and all 127 at K = 196 |
| network_layers | 196 -> 64 and 64 -> 10 at M = 100 |
| buffer_accesses_follow_the_tile_order | Every address on the buffer ports, in order |
| host_noise_while_busy | Random start, sizes, reads and unrelated writes while a layer runs |
| start_again_at_once | Next start already high when done rises |
| reset_in_mid_layer | Reset at nine different points at most, then a clean layer |
| empty_layer | A size of zero |

This is more than 2,000 layers and 14 million MACs. At N = 1 and 2 the 196 -> 64 layer is skipped,
because it does not fit the 8,192-row test buffers; Phase 5 needs it there with larger buffers.

To check the tests themselves, 35 bugs were put into copies of the Verilog one at a time: preload or
next tile one cycle early, wrong tile order, missing accumulation, missing forwarding, and similar.
The tests at N = 1 and 3 failed for 34. The other one adds a buffer read whose result is never used,
so it changes no result.

## Fixed: a second `make -j4` could skip simulations

In the Phase 1 and 2 package, `make -j4` could skip simulations when it was run again without
changes, and still end without an error. cocotb deletes the old results and runs the simulation as
two separate steps, and `-j` ran them side by side. A first run in a fresh folder was not affected.
Now every run simulates everything, and the summary line fails if a result is missing.

## Synthesis check

Yosys builds the top level at N = 1, 3 and 8 (with 32-row buffers) with no latches and keeps the
three buffers as memories. `iverilog -g2005 -Wall` and `verilator --lint-only -Wall` give no warnings.
