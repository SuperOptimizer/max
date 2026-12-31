#!/bin/sh
# build.sh [PROGRAM...]: max's programs into out/, with our mcc against nwc (NWC: its checkout, built; the laptop's nwc main without); Windows or Linux. A program is src/NAME.c; uw is tools/uw, stk tools/stack, synscroll tools/synscroll. EXTRA: objects to link before nwc
HM=${MAX_HOME:-$(cygpath -m ~ 2>/dev/null || echo ~)}   # the folder that holds the working folders
set -e
case $(uname -s) in Linux) H=linux-x64 X= L=build D=/root ;; *) H=windows-x64 X=.exe L=out D=$HM/win ;; esac
M=$HM/nwc   # the laptop's checkout of nwc main
[ "$H" = linux-x64 ] || : "${NWC:=$M}"
: "${NWC:=$D/nwc}"
# the mcc: the one nwc's README says it was tested with, where it lies as $D/mcc-REVISION; else $D/mcc
t=$(sed -n 's/.*tested with mcc \([0-9a-f]\{7,\}\).*/\1/p' "$NWC/README.md" 2>/dev/null | head -n 1)
if [ -z "$MCCDIR" ]; then
  MCCDIR=$D/mcc; [ -z "$t" ] || [ ! -f "$D/mcc-$t/mcc$X" ] || MCCDIR=$D/mcc-$t
  v=$(head -n 1 "$MCCDIR/VERSION" 2>/dev/null) || :
  [ -z "$t" ] || [ "$v" = "$t" ] || echo "build.sh: WARNING: nwc was tested with mcc $t, which does not lie in $D/mcc-$t; $MCCDIR is ${v:-of no known revision}" >&2
fi
cd "$(dirname "$0")"; mkdir -p out
# what is linked, and whether it is old: the default was a copy of 23 December for days, and steps took 2.3 times their time (27 December). A library older than its own sources is not linked on the laptop: the headers are not its own (STALE=1: it is)
A=$NWC/$L/libnwc.a; [ -f "$A" ] || { echo "build.sh: no $A: build nwc first" >&2; exit 1; }
day() { git -C "$1" log -1 --format=%ct "$2" 2>/dev/null || echo 0; }
h=$(day "$NWC" HEAD); o=$(day "$NWC" origin/main); m=$(day "$M" origin/main); [ "$m" -gt "$o" ] && o=$m
echo "build.sh: nwc $(git -C "$NWC" log -1 --format='%h of %cs' 2>/dev/null || echo 'of no known revision') ($NWC, library of $(date -r "$A" +%Y-%m-%dT%H:%M)), mcc $(head -n 1 "$MCCDIR/VERSION" 2>/dev/null || echo 'of no known revision') ($MCCDIR)" >&2
[ "$h" = 0 ] || [ $((o - h)) -le 172800 ] || echo "build.sh: WARNING: this nwc is $(((o - h) / 86400)) days behind nwc's origin/main; NWC=CHECKOUT takes another" >&2
n=$(find "$NWC/src" "$NWC/include" -name '*.[ch]' -newer "$A" 2>/dev/null | wc -l)
[ "$n" -eq 0 ] || { echo "build.sh: $A is older than $n of its sources: build it again (in $NWC: $MCCDIR/mcc$X make MCC=$MCCDIR/mcc$X -j8 all)" >&2; [ "$H" = linux-x64 ] || [ "$STALE" = 1 ] || exit 1; }   # (on a rented machine a word only: files unpacked there bear any date)
for p in ${*:-train infer box}; do
  case $p in uw) s=$(ls tools/uw/*.c); "$MCCDIR/mcc$X" -O2 -c tools/uw/uwgpu.cu -o out/uwgpu.o; s="$s out/uwgpu.o" ;; stk) s=$(ls tools/stack/*.c) ;; synscroll) s=tools/synscroll/synscroll.c ;; *) s=src/$p.c ;; esac
  # shellcheck disable=SC2086
  "$MCCDIR/mcc$X" -std=c23 -Wall -Wextra -O2 -march=${ARCH:-native} -ffast-math -fno-finite-math-only -g -D_GNU_SOURCE -I"$NWC/include" -isystem "$MCCDIR/$H/ext/include" \
    -o "out/$p$X" $s $EXTRA "$NWC/$L/libnwc.a" -L"$MCCDIR/cuda/lib64" -L"$MCCDIR/$H/ext/lib" -lcudart -lblosc -lzstd -llz4 -lz -lm -lpthread
done
