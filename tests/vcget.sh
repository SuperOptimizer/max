#!/bin/sh
# vcget.sh [web]: tools/box.h: what is reserved is never fetched; web: and two small boxes from the server, 5 MB
cd "$(dirname "$0")/.."; cp tests/vcget.c src/vcgettest.c; sh build.sh vcgettest; r=$?; rm src/vcgettest.c; [ $r = 0 ] || exit 1; ./out/vcgettest $1 $$; r=$?; rm -rf out/vcget-box-$$ out/vcget-some-$$; exit $r
