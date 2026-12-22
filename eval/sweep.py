"""Simulates every configuration of the evaluation and writes the counters to results/sweep.csv.

    python eval/sweep.py        # about a minute on 4 cores

Each configuration is one batch of MNIST test images through both layers of the network. Cycle
counts do not depend on the data, so one batch is enough. eval/plots.py turns the file into the
plots and tables.
"""
import csv
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "eval" / "results"

# (N, M, double buffering)
SIZE_SWEEP = [(N, 100, d) for N in (1, 2, 4, 8, 16) for d in (1, 0)]
BATCH_SWEEP = [(8, M, 1) for M in (1, 10, 100)]
CONFIGS = list(dict.fromkeys(SIZE_SWEEP + BATCH_SWEEP))


def main():
    names = ["_".join(map(str, c)) for c in CONFIGS]
    # Started from a Makefile, this script must not hand that make's -j settings to its own.
    env = {k: v for k, v in os.environ.items() if k not in ("MAKEFLAGS", "MFLAGS", "MAKELEVEL")}
    jobs = min(os.cpu_count() or 1, 8)
    print(f"{len(names)} configurations, {jobs} at a time", flush=True)
    subprocess.run(["make", "-s", "-C", str(ROOT / "tb"), f"-j{jobs}"] +
                   [f"sweep-{n}" for n in names], check=True, env=env, stdout=subprocess.DEVNULL)

    rows = []
    for name in names:
        path = ROOT / "tb" / "sim_build" / f"sweep_{name}" / "sweep.json"
        if not path.exists():       # make does not notice a failed cocotb test
            sys.exit(f"no result for {name}; run `make -C tb sweep-{name}` to see why")
        rows += json.loads(path.read_text())

    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / "sweep.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for N, M, d in CONFIGS:
        cycles = sum(r["cycles"] for r in rows if (r["N"], r["M"], r["double"]) == (N, M, d))
        print(f"N={N:<3} M={M:<4} double buffering {'on ' if d else 'off'}  "
              f"{cycles / M:>10,.2f} cycles per image")
    print("wrote eval/results/sweep.csv")


if __name__ == "__main__":
    main()
