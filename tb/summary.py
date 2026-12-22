"""Adds up the results of all simulations. Called at the end of `make`.

    python3 summary.py <results.xml> ...

Fails if a results file is missing, so a simulation that did not run cannot pass unnoticed.
"""
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

total = failed = skipped = 0
missing = []
for name in sys.argv[1:]:
    if not Path(name).exists():
        missing.append(name)
        continue
    for case in ET.parse(name).getroot().iter("testcase"):
        kinds = {child.tag for child in case}
        total += 1
        failed += bool(kinds & {"failure", "error"})
        skipped += "skipped" in kinds
runs = len(sys.argv) - 1 - len(missing)
print(f"\n{runs} simulations, {total} tests: {total - failed - skipped} passed, "
      f"{failed} failed, {skipped} skipped")
for name in missing:
    print(f"NO RESULT: {name}")
sys.exit(1 if failed or missing or not total else 0)
