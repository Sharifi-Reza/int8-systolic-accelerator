# Phase 5 notes: evaluation, area and clock

The results are in the [README](../README.md), and all tables in
[results.md](../eval/results/results.md). These notes explain how the numbers are made.

## Run it

```text
python eval/sweep.py       # 12 configurations, writes eval/results/sweep.csv
synth/run_area.sh          # Yosys, writes eval/results/area.csv
synth/build_opensta.sh     # once, builds OpenSTA from source
synth/run_timing.sh        # OpenSTA, writes eval/results/timing.csv
python eval/plots.py       # two plots and results.md from the three .csv files
```

`make sweep`, `make area`, `make timing` and `make plots` do the same. The .csv files are saved in the
project, so `plots.py` also works on its own.

## Sweeps

- Each configuration is one batch of MNIST test images through both layers. `tb/test_sweep.py` checks
  sums, cycles and access counts, and then writes down the hardware's counters.
- The model is the spec's formula with c = 0. The gap is 6 cycles per batch everywhere, 3 per layer.
- The spec counts c once per tile when double buffering is off. Here it is once per layer in both modes
  (see [phase3-notes.md](phase3-notes.md)).
- "Padding" and "waiting" in results.md come from the counters. Each input row read keeps all N × N PEs
  busy for one cycle, so input reads / cycles is the share of time in which the array streams. What is
  left is waiting, and streaming minus useful is padding.

## Area

- One PE, and `systolic_core` (array, skew and de-skew), flattened, with the Nangate45 typical corner.
- **Difference from the spec's script:** `abc` also gets `-constr synth/abc.constr`. Without it nothing
  splits nets with a high fan-out, and one small inverter drives 2,726 flip-flops at N = 8. OpenSTA then
  reports a reset path of 11.9 ns, which says nothing about the design. With the option ABC adds buffers
  and picks drive strengths. The spec's script gives 65,209 µm² at N = 8, this one 68,400 µm².
- **How exact the numbers are.** The scripts give the same result every time. But when the same commands
  were typed in directly instead of read from `synth.ys`, the internal net names changed, and N = 8 came
  out at 64,739 µm² and 770 MHz. Differences of about 5% in area or 3% in clock mean nothing.
- An N = 1 array is smaller than one PE because its partial-sum input is always 0, so its adder
  disappears. The same happens in the top row of every array, which is why small arrays need less area
  per PE than a single PE.
- Switching double buffering off does not remove the shadow registers, so the area is the same.

## Clock

- OpenSTA reads the same netlist as the area. The slowest path gives 1.268 ns, or 789 MHz, at N = 8.
- That path starts at the swap flag register of one PE and runs through the next PE: weight multiplexer,
  multiplier, adder, partial-sum register. A path never crosses more than one PE, so N changes it only
  through the sum width and the fan-out.
- The estimate has no wires, no clock tree and no variation between chips. Full reports are written to
  `synth/build/array_<N>/timing.txt`.

## Check of the synthesized netlist

The N = 4 and N = 8 netlists were put back into `accel_top` in place of the Verilog array and simulated
gate by gate. The tests `small_sizes` and `extreme_values` passed at N = 4, and `one_vector_many_tiles`
and `extreme_values` at N = 8, with the same sums and cycles. This was done once by hand and is not part
of `make test`.

## Files

| File | What it is |
| --- | --- |
| `Makefile`, `requirements.txt` | One command for each step; the Python packages |
| `tb/test_sweep.py` | One configuration of the sweep |
| `eval/sweep.py`, `eval/plots.py` | Run all of them; draw the plots and write the tables |
| `synth/run_area.sh`, `synth.ys`, `abc.constr`, `area.py` | Area |
| `synth/run_timing.sh`, `sta.tcl`, `build_opensta.sh` | Clock |
| `docs/block-diagram.svg`, `pe.svg`, `waveform.png` | Pictures for the README |

The RTL did not change in this phase. In the older Python files only comments changed.
