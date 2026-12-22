"""Collects the areas from the Yosys reports. Called by run_area.sh.

    python3 area.py <N> ... [--save]        # --save writes eval/results/area.csv
"""
import csv
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def report(name):
    """(area in um^2, flip-flop area, number of flip-flops)"""
    text = (HERE / "build" / name / "stat.txt").read_text()
    if "Area for cell type" in text:
        sys.exit(f"{name}: some cells have no area, so the total is wrong")
    area = float(re.search(r"Chip area for (?:top )?module .*: ([\d.]+)", text)[1])
    seq = float(re.search(r"used for sequential elements: ([\d.]+)", text)[1])
    ffs = sum(int(n) for n in re.findall(r"^\s*(\d+)\s+\S+\s+DFF\w*$", text, re.M))
    return area, seq, ffs


rows = []
for N in (int(a) for a in sys.argv[1:] if a != "--save"):
    pe, _, pe_ffs = report(f"pe_{N}")
    array, seq, ffs = report(f"array_{N}")
    rows.append(dict(N=N, pe_um2=round(pe, 1), pe_ffs=pe_ffs, array_um2=round(array, 1),
                     array_ff_um2=round(seq, 1), array_ffs=ffs))

print(f"\n{'N':>3} {'one PE um^2':>12} {'array um^2':>12} {'array / N^2':>12} {'flip-flops':>11}")
for r in rows:
    print(f"{r['N']:>3} {r['pe_um2']:>12,.1f} {r['array_um2']:>12,.1f} "
          f"{r['array_um2'] / r['N']**2:>12,.1f} {r['array_ffs']:>11,}")
if "--save" in sys.argv:
    with open(HERE.parent / "eval" / "results" / "area.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print("wrote eval/results/area.csv")
