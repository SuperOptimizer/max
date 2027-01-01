#!/bin/sh
# windaug.sh [SIDE]: src/windaug.h (what wind96 may do to a training crop): scan and labels bend alike, nothing outside the scan is lit, nothing is asked in a hole; SIDE 512: with the times of a real crop
cd "$(dirname "$0")/.."; cp tests/windaug.c src/windaugtest.c; sed -i 's|\.\./src/||' src/windaugtest.c; sh build.sh windaugtest; rm src/windaugtest.c; exec ./out/windaugtest* ${1:-256}
