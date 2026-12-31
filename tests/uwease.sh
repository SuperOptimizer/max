#!/bin/sh
# uwease.sh [N]: tools/uw/uwease.h (the easing of uw fill) against its rule written down plainly; N: timed on a volume of that row length instead
cd "$(dirname "$0")/.."; cp tests/uwease.c src/uweasetest.c; sh build.sh uweasetest; rm src/uweasetest.c; exec ./out/uweasetest* $1
