#!/bin/sh
# windzarr.sh DIR: builds src/windzarr.c and the reader's test and runs tests/windzarr.py in DIR, a new folder; PYTHON: one with numpy, zstandard and volcomp_zarr (and zarr), VOLCOMP_LIB: its library
cd "$(dirname "$0")/.."; cp tests/windzarr.c src/windzarrtest.c; sed -i 's|\.\./src/||' src/windzarrtest.c; sh build.sh windzarr windzarrtest; r=$?; rm src/windzarrtest.c; [ $r = 0 ] || exit 1; mkdir "$1" && exec ${PYTHON:-python} tests/windzarr.py "$1"
