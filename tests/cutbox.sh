#!/bin/sh
# cutbox.sh [SIDE]: src/cutbox.h (a crop cut out of a box of the scan, stretched, mirrored, turned) against its rule written down plainly; SIDE: timed at that size instead
cd "$(dirname "$0")/.."; cp tests/cutbox.c src/cutboxtest.c; sed -i 's|\.\./src/||' src/cutboxtest.c; sh build.sh cutboxtest; rm src/cutboxtest.c; exec ./out/cutboxtest* $1
