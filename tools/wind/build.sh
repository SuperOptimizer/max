#!/bin/sh
# build.sh: out/vcbox of max from tools/bench/p3/vcbox.c, and synth's bignet and meshbox. MCCDIR, NWC (built), SYNTH as for synth's build.sh
set -e
D=$(cd "$(dirname "$0")/../.." && pwd); case $(uname -s) in Linux) H=linux-x64 X= L=build ;; *) H=windows-x64 X=.exe L=out; D=$(cygpath -m "$D") ;; esac
mkdir -p "$D/out"; "$MCCDIR/mcc$X" -std=c23 -O2 -march=native -D_GNU_SOURCE -I"$NWC/include" -isystem "$MCCDIR/$H/ext/include" -o "$D/out/vcbox$X" "$D/tools/bench/p3/vcbox.c" "$NWC/$L/libnwc.a" -L"$MCCDIR/cuda/lib64" -L"$MCCDIR/$H/ext/lib" -lcudart -lblosc -lzstd -llz4 -lz -lm -lpthread
sh "${SYNTH:-$D/../synth}/build.sh" bignet meshbox 2>&1 | grep -v "defined but not used" || true
