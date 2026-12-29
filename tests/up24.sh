#!/bin/sh
# up24.sh: src/up24.h on nwc's CPU backend
cd "$(dirname "$0")/.."; cp tests/up24.c src/up24test.c; sed -i 's|\.\./src/||' src/up24test.c; sh build.sh up24test; rm src/up24test.c; MCUDA_BACKEND=cpu NWC_TUNE=0 NWC_SEARCH=0 ./out/up24test*
