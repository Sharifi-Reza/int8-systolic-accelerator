"""Draws the two plots and writes the results tables, from the files in eval/results/.

    python eval/plots.py        # after eval/sweep.py; area.csv and timing.csv are used if present

Writes utilization.png, cycles.png and results.md into eval/results/.
"""
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt     # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "eval" / "results"
sys.path.insert(0, str(ROOT / "model"))
from analytical import layer_cycles     # noqa: E402

LAYERS = ((196, 64), (64, 10))
MACS = sum(K * J for K, J in LAYERS)    # per image
SIZES = (1, 2, 4, 8, 16)
BLUE, ORANGE = "#257de0", "#f47230"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def read(name):
    path = RESULTS / name
    if not path.exists():
        return []
    with open(path) as f:
        return [{k: v if k == "layer" else float(v) if "." in v else int(v) for k, v in r.items()}
                for r in csv.DictReader(f)]


class Run:
    """One configuration: both layers added up."""

    def __init__(self, rows, N, M, double):
        rows = [r for r in rows if (r["N"], r["M"], r["double"]) == (N, M, double)]
        assert len(rows) == len(LAYERS), f"sweep.csv has no N={N} M={M} double={double}"
        self.N, self.M, self.double, self.layers = N, M, double, rows
        self.cycles = sum(r["cycles"] for r in rows)
        self.model = model_cycles(N, M, double)
        self.per_image = self.cycles / M
        self.utilization = 100 * M * MACS / (N * N * self.cycles)
        # A PE does useful work, multiplies padding, or waits. Every input read feeds N rows of
        # one tile, which keeps all N x N PEs busy for one cycle.
        self.streaming = 100 * sum(r["i_reads"] for r in rows) / self.cycles
        self.padding = self.streaming - self.utilization
        self.waiting = 100 - self.streaming


def model_cycles(N, M, double):
    """The spec's formulas with no overhead (c = 0), both layers."""
    return sum(layer_cycles(N, M, K, J, bool(double), c=0) for K, J in LAYERS)


# ------------------------------------------------------------------------------ plots

def axes(title, ylabel):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": INK,
                         "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})
    fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=160)
    ax.set_title(title, loc="left", fontsize=11.5, fontweight="bold", pad=12)
    ax.set_xlabel("Array size N (N x N PEs)")
    ax.set_ylabel(ylabel)
    ax.set_xscale("log", base=2)
    ax.set_xticks(SIZES, [str(n) for n in SIZES])
    ax.minorticks_off()
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(AXIS)
    ax.tick_params(length=0)
    return fig, ax


def points(ax, runs, color, marker, label):
    ax.plot([r.N for r in runs], [r.y for r in runs], marker, color=color, markersize=8,
            markeredgecolor="white", markeredgewidth=1.5, label=label, zorder=4)


def plot_utilization(on, off):
    fig, ax = axes("Utilization of the array, MNIST network, batches of 100",
                   "Useful MACs per PE and cycle (%)")
    every = range(1, 17)
    for runs, double, color, marker, name in ((on, 1, BLUE, "o", "Double buffering on"),
                                              (off, 0, ORANGE, "s", "Double buffering off")):
        ax.plot(every, [100 * 100 * MACS / (N * N * model_cycles(N, 100, double)) for N in every],
                color=color, linewidth=2, label=f"{name}, model", zorder=3)
        for r in runs:
            r.y = r.utilization
        points(ax, runs, color, marker, f"{name}, measured")
        ax.annotate(f"{runs[3].y:.1f}%", (8, runs[3].y), xytext=(0, 10),
                    textcoords="offset points", ha="center", color=INK)
    ax.set_ylim(0, 108)
    ax.legend(frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(RESULTS / "utilization.png")


def plot_cycles(on, off):
    fig, ax = axes("Cycles per image, MNIST network, batches of 100", "Cycles per image (log scale)")
    ax.plot(SIZES, [MACS / N**2 for N in SIZES], color=INK2, linewidth=1.5, linestyle=(0, (6, 4)),
            label=f"Ideal: {MACS:,} / N\N{SUPERSCRIPT TWO}", zorder=2)
    for runs, color, marker, name in ((off, ORANGE, "s", "Double buffering off, measured"),
                                      (on, BLUE, "o", "Double buffering on, measured")):
        for r in runs:
            r.y = r.per_image
        points(ax, runs, color, marker, name)
    ax.set_yscale("log")
    ax.set_yticks([100, 1000, 10000], ["100", "1,000", "10,000"])
    ax.minorticks_off()
    ax.annotate(f"{on[3].y:.1f}", (8, on[3].y), xytext=(-9, -13), textcoords="offset points",
                ha="right", color=INK)
    ax.annotate(f"{off[3].y:.1f}", (8, off[3].y), xytext=(9, 5), textcoords="offset points",
                color=INK)
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(RESULTS / "cycles.png")


# ------------------------------------------------------------------------------ tables

def table(head, rows):
    lines = [head, ["---"] * len(head)] + rows
    return "\n".join("| " + " | ".join(map(str, r)) + " |" for r in lines) + "\n"


def write_tables(on, off, batches):
    area = {r["N"]: r for r in read("area.csv")}
    ns = {r["N"]: r["min_period_ns"] for r in read("timing.csv")}
    both = [r for pair in zip(on, off) for r in pair]
    base = {1: on[0].cycles, 0: off[0].cycles}

    parts = ["<!-- Written by eval/plots.py. Do not edit. -->\n",
             "## Array size, M = 100\n",
             table(["N", "Double buffer", "Cycles per image", "Utilization", "Gap to model",
                    "Speedup over N = 1", "Array area (µm²)"],
                   [[r.N, "yes" if r.double else "no", f"{r.per_image:,.2f}",
                     f"{r.utilization:.1f}%",
                     f"+{r.cycles - r.model} cycles ({100 * (r.cycles / r.model - 1):.3f}%)",
                     f"{base[r.double] / r.cycles:.1f}×",
                     f"{area[r.N]['array_um2']:,.0f}" if r.N in area else ""] for r in both]),
             "## Batch size, N = 8, double buffering on\n",
             table(["M", "Cycles per image", "Model", "Utilization"],
                   [[r.M, f"{r.per_image:,.1f}", f"{r.model / r.M:,.1f}", f"{r.utilization:.1f}%"]
                    for r in batches]),
             "## Where the PE cycles go\n",
             table(["N", "M", "Double buffer", "Useful", "Padding", "Waiting"],
                   [[r.N, r.M, "yes" if r.double else "no", f"{r.utilization:.1f}%",
                     f"{r.padding:.1f}%", f"{r.waiting:.1f}%"] for r in both + batches[:-1]]),
             "## Buffer accesses, both layers, M = 100\n",
             table(["N", "Weight reads", "Input reads", "Output reads", "Output writes"],
                   [[r.N] + [f"{sum(row[c] for row in r.layers):,}"
                             for c in ("w_reads", "i_reads", "o_reads", "o_writes")] for r in on])]
    if area:
        parts += ["## Area and clock, 45 nm, before layout\n",
                  table(["N", "One PE (µm²)", "Array (µm²)", "Flip-flops in the array",
                         "Slowest path (ns)", "Clock (MHz)"],
                        [[N, f"{a['pe_um2']:,.0f}", f"{a['array_um2']:,.0f}",
                          f"{a['array_ffs']:,}", f"{ns[N]:.3f}" if N in ns else "",
                          f"{1000 / ns[N]:.0f}" if N in ns else ""] for N, a in area.items()])]
    (RESULTS / "results.md").write_text("\n".join(parts), encoding="utf-8")


def main():
    rows = read("sweep.csv")
    if not rows:
        sys.exit("eval/results/sweep.csv is missing, run eval/sweep.py first")
    on, off = ([Run(rows, N, 100, d) for N in SIZES] for d in (1, 0))
    batches = [Run(rows, 8, M, 1) for M in (1, 10, 100)]
    plot_utilization(on, off)
    plot_cycles(on, off)
    write_tables(on, off, batches)
    print("wrote utilization.png, cycles.png and results.md in eval/results/")


if __name__ == "__main__":
    main()
