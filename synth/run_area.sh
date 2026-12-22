#!/usr/bin/env bash
# Area of one PE and of the array with skew and de-skew, for every array size.
#
#   synth/run_area.sh            all sizes, two to three minutes; writes eval/results/area.csv
#   synth/run_area.sh 4 8        only these sizes; prints them and leaves area.csv alone
#
# LIB=<path> uses a liberty file you already have. Otherwise it is downloaded once from
# OpenROAD-flow-scripts. It is not part of this repo because its header restricts redistribution.
set -euo pipefail
cd "$(dirname "$0")"
YOSYS=${YOSYS:-yowasp-yosys}
URL=https://raw.githubusercontent.com/The-OpenROAD-Project/OpenROAD-flow-scripts/ed27c0da399fac7fbd82792449c6ce408c7f553e/flow/platforms/nangate45/lib/NangateOpenCellLibrary_typical.lib
SHA256=8d540a4d4cf6d09d27c87ad067857a9c0c2eeb023ab7a56e058cd3113db4e9b1

mkdir -p build
if [ -n "${LIB:-}" ]; then
    cp "$LIB" build/cells.lib
elif [ ! -f build/cells.lib ]; then
    echo "downloading the Nangate45 liberty file"
    curl -fsSL "$URL" -o build/cells.lib.part
    echo "$SHA256  build/cells.lib.part" | sha256sum -c --quiet
    mv build/cells.lib.part build/cells.lib
fi

# synthesize <name> <top module> <parameters>: the result goes to build/<name>/
synthesize() {
    mkdir -p "build/$1"
    cd "build/$1"
    rm -f stat.txt netlist.v
    "$YOSYS" -q -p "read_verilog ../../../rtl/pe.v ../../../rtl/delay_line.v \
        ../../../rtl/input_skew.v ../../../rtl/systolic_array.v ../../../rtl/output_deskew.v \
        ../../../rtl/systolic_core.v; hierarchy -top $2 $3; script ../../synth.ys" > yosys.log 2>&1 \
        || { echo "Yosys failed, see synth/build/$1/yosys.log" >&2; exit 1; }
    echo "  $1 done"
}
export -f synthesize
export YOSYS

sizes=("$@")
[ $# -gt 0 ] || sizes=(1 2 4 8 16)
"$YOSYS" -V          # the first run of yowasp-yosys compiles itself, so do that only once
for ((k = ${#sizes[@]} - 1; k >= 0; k--)); do       # the largest array first, it takes longest
    N=${sizes[k]}
    psw=16; while (( (1 << (psw - 16)) < N )); do psw=$((psw + 1)); done
    printf '%s\0%s\0%s\0' "array_$N" systolic_core "-chparam N $N"
    printf '%s\0%s\0%s\0' "pe_$N" pe "-chparam PSW $psw"
done | xargs -0 -n 3 -P "$(nproc)" bash -c 'set -e; synthesize "$@"' _

if [ $# -gt 0 ]; then
    python3 area.py "${sizes[@]}"
else
    python3 area.py "${sizes[@]}" --save
fi
