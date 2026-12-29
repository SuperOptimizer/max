#!/bin/sh
# holes.sh: crop_holes (src/crop.h)
HM=${MAX_HOME:-$(cygpath -m ~ 2>/dev/null || echo ~)}   # the folder that holds the working folders
cd "$(dirname "$0")/.."; mkdir -p out; "${MCCDIR:-$HM/win/mcc}"/mcc* -std=c23 -O2 -march=native -o out/holes.exe tests/holes.c -lm && out/holes.exe && echo ok
