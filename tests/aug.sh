#!/bin/sh
# aug.sh: tests/aug.c, built by the way of build.sh
set -e; cd "$(dirname "$0")/.."; cp tests/aug.c src/augtest.c; sh build.sh augtest; rm src/augtest.c; exec out/augtest
