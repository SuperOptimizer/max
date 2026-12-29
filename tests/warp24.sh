#!/bin/sh
# warp24.sh [F]: src/warp24.h against the CPU's warp (F: on the GPU at that size; without: nwc's CPU backend, 64)
cd "$(dirname "$0")/.."; cp tests/warp24.c src/warp24test.c; sed -i 's|\.\./src/||' src/warp24test.c; sh build.sh warp24test; rm src/warp24test.c; [ -n "$1" ] && exec ./out/warp24test* "$1"; MCUDA_BACKEND=cpu NWC_TUNE=0 NWC_SEARCH=0 ./out/warp24test*
