#!/usr/bin/env bash
# Clock frequency of the netlists from run_area.sh, with OpenSTA.
#
#   synth/run_timing.sh          writes eval/results/timing.csv; the full reports with the slowest
#                                path go to synth/build/array_<N>/timing.txt
#
# STA=<path> chooses the OpenSTA program. Otherwise it is `sta` from your PATH, or the one that
# build_opensta.sh built.
set -euo pipefail
cd "$(dirname "$0")"
STA=${STA:-$(command -v sta || echo "$PWD/opensta/sta")}
[ -x "$STA" ] || { echo "OpenSTA not found. Run synth/build_opensta.sh, or set STA=<path>" >&2; exit 1; }
[ -f build/array_8/netlist.v ] || { echo "no netlists yet, run synth/run_area.sh first" >&2; exit 1; }

out=../eval/results/timing.csv
echo "N,min_period_ns" > $out.part
printf '%3s %16s %12s\n' N "slowest path ns" MHz
for N in 1 2 4 8 16; do
    N=$N "$STA" -no_splash -no_init -exit sta.tcl > "build/array_$N/timing.txt" 2>&1
    ns=$(awk '$1 == "RESULT" { print $3 }' "build/array_$N/timing.txt")
    [ -n "$ns" ] || { echo "OpenSTA failed, see synth/build/array_$N/timing.txt" >&2; exit 1; }
    echo "$N,$ns" >> $out.part
    awk -v n="$N" -v p="$ns" 'BEGIN { printf "%3d %16.3f %12.0f\n", n, p, 1000 / p }'
done
mv $out.part $out
echo "wrote eval/results/timing.csv"
