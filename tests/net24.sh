#!/bin/sh
# net24.sh: src/net24.h's norm, attention and coarse answers on nwc's CPU backend
cd "$(dirname "$0")/.."; cp tests/net24.c src/net24test.c; sed -i 's|\.\./src/||' src/net24test.c; sh build.sh net24test; rm src/net24test.c; export MCUDA_BACKEND=cpu NWC_TUNE=0 NWC_SEARCH=0
T=$(ls out/net24test out/net24test.exe 2>/dev/null | head -1); "$T" && "$T" 1; r=$?; rm -f out/net24test.nwc out/net24test.ans; exit $r
