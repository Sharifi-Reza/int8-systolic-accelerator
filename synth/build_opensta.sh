#!/usr/bin/env bash
# Builds OpenSTA for run_timing.sh. Ubuntu has no package for it. About three minutes on 4 cores.
#
#   sudo apt install git cmake g++ make tcl-dev swig bison flex libeigen3-dev zlib1g-dev
#   synth/build_opensta.sh       # the program ends up in synth/opensta/sta
set -euo pipefail
cd "$(dirname "$0")"
OPENSTA=796cda403f12824da342c81c8297b3b1f08adf50     # 2026-12-21, the version used for the README
CUDD=f54f533303640afd5dbe47a05ebeabb3066f2a25        # 3.0.0, a library OpenSTA needs

mkdir -p opensta
cd opensta
# fetch <folder> <repository> <commit>
fetch() {
    [ -d "$1" ] || git init -q "$1"
    git -C "$1" fetch -q --depth 1 "$2" "$3"
    git -C "$1" checkout -q FETCH_HEAD
}
fetch cudd-src https://github.com/cuddorg/cudd.git "$CUDD"
fetch opensta-src https://github.com/parallaxsw/OpenSTA.git "$OPENSTA"

echo "building CUDD, log in synth/opensta/cudd.log"
(
    cd cudd-src
    # Git does not keep file times. Without this, make would ask for one exact automake version.
    touch aclocal.m4; sleep 1; touch configure config.h.in Makefile.in
    ./configure --prefix="$PWD/../cudd"
    make -j"$(nproc)"
    make install
) > cudd.log 2>&1 || { echo "failed, see synth/opensta/cudd.log" >&2; exit 1; }

echo "building OpenSTA, log in synth/opensta/opensta.log"
(
    cmake -S opensta-src -B opensta-build -DCUDD_DIR="$PWD/cudd"
    cmake --build opensta-build -j"$(nproc)"
) > opensta.log 2>&1 || { echo "failed, see synth/opensta/opensta.log" >&2; exit 1; }
cp opensta-build/sta sta
echo "built synth/opensta/sta, version $(./sta -version)"
