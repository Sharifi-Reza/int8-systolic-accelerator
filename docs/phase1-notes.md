# Phase 1 notes: the processing element

## Run it

```text
pip install numpy cocotb yowasp-yosys     # plus Icarus Verilog
cd tb
make -j4            # lint, then the PE tests for N = 1, 2, 4, 8, 16
make pe-8 SEED=7    # one width, another random seed
make pe-8 WAVES=1   # writes sim_build/pe_8/pe.fst
```

## Behaviour the spec leaves open

| Case | What `rtl/pe.v` does |
| --- | --- |
| `load_w` while `en` is low | The shadow register still loads, as in the Phase 0 model |
| `load_w` and `swap_in` in the same cycle | The swap takes the shadow value from before the clock edge |
| `rst` together with `en` or `load_w` | Reset wins and clears every register, including both weights |
| Sum larger than PSW bits | Wraps. It cannot happen in a column of N PEs when PSW = 16 + ceil(log2 N) |

The PE has no valid bit, because the spec's port list has none. Phase 2 has to carry it next to
the PE.

## Tests (`tb/test_pe.py`)

Every test checks all four outputs on every cycle.

| Test | Covers |
| --- | --- |
| reset_clears_every_register | Reset wins over `en` and `load_w`; both weights are cleared |
| corner_values | All pairs of -128, -127, -1, 0, 1, 127 with sums at both ends of the PSW range |
| random_triples | 1,000 random (a, w, ps) |
| swap_in_mid_stream | The flagged vector uses the new weight, the one before it the old one |
| enable_low_holds_but_still_loads | `en` = 0 holds the data, and loading continues |
| random_control_and_data | 5,000 cycles with every input random |
| replays_every_pe_of_the_cycle_model | What each PE of the Phase 0 array saw over two tiles, register by register |
| every_product | All 65,536 pairs of INT8 operands |

To check the tests themselves, 13 bugs were put into copies of `pe.v` one at a time: an unsigned
operand (three variants), a swap one vector late, a 15-bit product, loading gated by `en`, and
similar. The N = 8 tests failed for all 13.

## Synthesis check

Yosys with Nangate45, N = 8 (PSW = 19): no latches, 44 flip-flops (8 + 8 + 8 + 19 + 1, as
expected), 1,002 um^2. This is a first look. The area numbers for the report come in Phase 5.

`iverilog -g2005 -Wall` and `verilator --lint-only -Wall` give no warnings. One Verilator width
warning is switched off in `pe.v`, where the 16-bit product is sign-extended on purpose.

`tb/pe.mk` is an extra file, not in the spec's layout: it holds the cocotb settings for one run.

The tests are written for DW = 8. At DW = 4 two of them fail because their fixed stimulus (such as
a = 10 or 99) does not fit in 4 bits; the other six pass or, for the cycle-model replay, are skipped.
