# Parameterized INT8 Systolic Array Accelerator for Neural Network Inference

**RTL design and architectural evaluation**

A weight-stationary systolic array in Verilog-2005 that multiplies INT8 matrices of any size. The array
size N is a parameter, and the hardware sequences its own tiles. It runs both matrix multiplications of
a quantized MNIST network, and every sum equals a NumPy reference bit for bit. An 8 × 8 array needs
216.5 cycles per image. **95.2% of its PE cycles do useful work, and the cycle count is within 0.03% of
the analytical model.** All results come from simulation and pre-layout synthesis.

![Block diagram](docs/block-diagram.svg)

## Results

A 196 → 64 → 10 network on MNIST, batches of M = 100 images, cycles from RTL simulation:

| N | Double buffer | Cycles per image | Utilization | Gap to model | Speedup over N = 1 | Array area (µm²) |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | yes | 13,184.08 | 100.0% | +0.000% | 1.0× | 724 |
| 2 | yes | 3,296.14 | 100.0% | +0.002% | 4.0× | 3,478 |
| 4 | yes | 832.26 | 99.0% | +0.007% | 15.8× | 15,870 |
| 8 | yes | 216.50 | 95.2% | +0.028% | 60.9× | 68,400 |
| 8 | no | 263.58 | 78.2% | +0.023% | 50.5× | 68,400 |
| 16 | yes | 56.98 | 90.4% | +0.105% | 231.4× | 291,225 |

- **Accuracy:** 97.49% in FP32 and 97.50% in INT8 on the 10,000 test images. The hardware ran the first
  1,000 and got 975 right (97.5%), the same as both.
- **Area:** 1,110 µm² for one PE at N = 8, 45 nm.
- **Clock:** 789 MHz for the 8 × 8 array, from OpenSTA on the same 45 nm netlist as the area. There is
  no layout, so wire delay is missing and a real chip would be slower.

The gap is 6 cycles per batch in every row: 3 per layer, for reading the weight buffer, reading the old
output row and writing the new one. The model leaves these out. The two N = 8 rows have the same area
because switching double buffering off changes only the schedule, not the PEs.
[All tables](eval/results/results.md), including the runs without double buffering, buffer accesses,
and area and clock for every N.

![Utilization against array size](eval/results/utilization.png)

![Cycles per image against array size](eval/results/cycles.png)

### What limits utilization

- **Padding.** W is cut into N × N tiles, and the edges are filled with zeros. At N = 8 this costs 4.6%
  of all PE cycles: 196 inputs fill 200 rows, and 10 outputs fill 16 columns. It explains the zigzag in
  the first plot, because some sizes divide 196, 64 and 10 better than others.
- **Loading weights.** Without double buffering the array stands idle while each tile loads and drains,
  18.1% of the time at N = 8 and 31.6% at N = 16. Double buffering cuts this to 0.2% and 1.7%.
- **Small batches.** A tile takes at least 3N − 2 cycles, however few vectors it gets. At N = 8 that is
  22 cycles, so M = 1 uses only 4.3% of the array:

| M at N = 8 | Cycles per image | Utilization |
| --- | --- | --- |
| 1 | 4,760.0 | 4.3% |
| 10 | 477.8 | 43.1% |
| 100 | 216.5 | 95.2% |

## How it works

![One processing element](docs/pe.svg)

**Dataflow.** PE(i, j) holds one weight, W[i][j]. Activations move right, partial sums move down, and each
PE adds activation × weight to the sum passing through. Column j delivers output j at the bottom.

**Skew.** Row i starts i cycles late, so each activation meets the partial sum of its own vector. The
de-skew delays the columns the other way, and each output vector leaves as one row.

**Double buffering.** Every PE has an active and a shadow weight. The next tile's weights shift into the
shadow registers while the current tile streams. A swap flag travels with the first vector of the new
tile, and each PE switches when it arrives.

**Tiling.** The controller runs all tiles along K for one group of N outputs, then moves to the next
group. The first tile of a group overwrites the output buffer and the others add to it.

The waveform shows a 3 × 3 array changing from one tile to the next (`make show` in `tb/`):

![Annotated waveform](docs/waveform.png)

### Design decisions

- **Why weight-stationary?** Weights stay in place for a whole batch, so the weight buffer is read only
  once per tile. At N = 8 and M = 100 that is 1,728 weight reads against 21,600 input reads. Partial sums
  stay narrow inside the array, and only the output buffer needs 32 bits.
- **Accumulator widths.** A column adds N products of 16 bits, so a partial sum needs
  PSW = 16 + ⌈log₂ N⌉ bits, 19 at N = 8. The full sum over K = 196 needs 24 bits. The output buffer has
  AW = 32, which allows K up to 65,536 and matches the INT32 biases.
- **Why the preload waits 2N − 2 cycles.** The swap flag needs that long from PE(0,0) to PE(N−1,N−1).
  Until it arrives, the last PE still needs the old value of its shadow register.
- **Short batches.** When M < 3N − 2, the array keeps running and gets invalid cycles. Stopping it would
  also stop the swap flag, and the preload would overwrite weights still in use.

## Verification

`make test` runs 46 Python tests and 207 simulation tests, all bit-exact against NumPy.

| Level | What is checked |
| --- | --- |
| PE | All 65,536 INT8 pairs, extreme sums, weight swap, every register on every cycle |
| Array | Single and back-to-back tiles at N = 1, 2, 3, 4, 8, 16, every PE against a Python cycle model |
| Top level | Random layer sizes, extreme values and the network layers, with and without double buffering |
| Network | 1,000 MNIST images: 74,000 sums equal to the NumPy integer network |

The top-level and network tests run 2,158 layers with 28 million MACs. Each layer is checked for exact
sums, exact cycles and exact buffer access counts.

## Assumptions and limitations

- Simulation only, no FPGA or chip. Data is already in the on-chip buffers, and DRAM is not modelled.
- Bias, ReLU, rescaling and argmax run in Python. That work and the host's buffer accesses are not in
  the cycle counts.
- Area and clock cover the array with skew and de-skew, not the buffers and the controller. Synthesis
  is a heuristic: starting the same script in a slightly different way changed the area by about 5% and
  the clock by about 3%.
- Row 0 of the array takes its data straight from the input buffer. A real memory answers later than the
  register assumed here, so a chip would need one more pipeline register there or a slower clock.
- The host pads the matrices and must check that a layer fits the buffers.
- No comparison with CPUs or GPUs is claimed.

## Run it

Needs Linux, or WSL2 on Windows, with Python 3.10 or newer.

```bash
sudo apt install iverilog make curl python3-venv       # gtkwave too, for waveforms
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

make test -j4                 # everything, one to two minutes on 4 cores
python eval/sweep.py          # all cycle counts, about a minute
synth/run_area.sh             # area, a few minutes; downloads the 45 nm library
python eval/plots.py          # plots and tables, in eval/results/
```

The clock frequency needs OpenSTA, which has to be built once:

```bash
sudo apt install git cmake g++ tcl-dev swig bison flex libeigen3-dev zlib1g-dev
synth/build_opensta.sh        # about three minutes
synth/run_timing.sh           # after run_area.sh
python eval/plots.py
```

To see the hardware at work, run `make show-mnist`, `make show` or `make show-top` in `tb/`. The trained
weights are included. Training again needs PyTorch, see [docs/phase4-notes.md](docs/phase4-notes.md).

## Files

| Folder | Contents |
| --- | --- |
| `rtl/` | The Verilog. `accel_top.v` is the top level and explains how a host uses it |
| `model/` | Reference in NumPy, cycle model, formulas, training and quantization |
| `tb/` | cocotb tests and demos |
| `eval/` | Sweeps, plots, results |
| `synth/` | Yosys and OpenSTA scripts |
| `docs/` | Diagrams, and notes on each phase with design choices and test details |

"The spec" in the notes and comments is the written plan the project was built from. It is not included here.

## Future work

- Bit-sliced PE for INT8 and INT4 weights
- Bias, ReLU and rescaling in hardware
- Per-channel weight scales
- Weight loading along the skew, to hide the preload for smaller batches
- Energy estimate from the access counters
- Output-stationary version, to compare the two dataflows
- Place and route, or an FPGA version

## License

The code, the documentation and the trained weights are under the [MIT license](LICENSE). The MNIST
images in `model/` are not: they are by Yann LeCun, Corinna Cortes and Christopher J.C. Burges, under
CC BY-SA 3.0. See [model/DATA_LICENSE.md](model/DATA_LICENSE.md). The Nangate 45 nm library is not included, and
`synth/run_area.sh` downloads it.
