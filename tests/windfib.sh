#!/bin/sh
# windfib.sh: src/windfib.h tells level from upright fibres on a made crop
cd "$(dirname "$0")/.."; cp tests/windfib.c src/windfibtest.c; sed -i 's|\.\./src/||' src/windfibtest.c; sh build.sh windfibtest; rm src/windfibtest.c; exec ./out/windfibtest* "$@"
