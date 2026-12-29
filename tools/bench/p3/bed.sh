#!/bin/sh
# bed.sh WORK first | bed.sh WORK arm NAME [LAYSHEET.py BRIDGE.py [LEVVOTE.so]]: the steps after the votes on the test bed, three slabs from the middle of PHerc0332, and the fibres' judgement (docs/wsm.md, "The test bed")
# BED: the folder with the kept votes. From a checkout of max with bin/uw, bin/laysolve.so and bin/levvote.so (or UW, LAYSOLVE, LEVVOTE). What is done in WORK is left as it is; an arm is one version of laysheet.py's second laying, bridge.py and levels.py's sums, everything before it shared. LOT=1 (2, ..) with an arm: a fiftieth of the fibres' tiles left out by lot, the measure of chance. Judge both versions with the same lots
set -e
: "${BED:=/mnt/c/Users/$USER/wsm/data/p0332bed}" "${NT:=12}"
MAX=$(cd "$(dirname "$0")/../../.." && pwd); mkdir -p "$1"; W=$(cd "$1" && pwd); S=0332; D=$W/$S; WHAT=$2; K="-2 -1 0"; P="nice python3 -W ignore"; M=max/tools/bench/p3; X=J; B=lay
full() { [ -z "$1" ] || (cd "$(dirname "$1")" && echo "$PWD/$(basename "$1")"); }
N=$3; LS=$(full "${4:-$MAX/tools/bench/p3/laysheet.py}"); BR=$(full "${5:-$MAX/tools/bench/p3/bridge.py}"); LV=$(full "$6")
UW=$(full "${UW:-$MAX/bin/uw}"); LAYSOLVE=$(full "${LAYSOLVE:-$MAX/bin/laysolve.so}"); LEVVOTE=${LV:-$(full "${LEVVOTE:-$MAX/bin/levvote.so}")}
export UW LAYSOLVE LEVVOTE UW_THREADS="$NT" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 STEPS=1500 STEPS2=600
for f in "$UW" "$LAYSOLVE" "$LEVVOTE" "$LS" "$BR"; do [ -e "$f" ] || { echo "bed: no $f"; exit 1; }; done
t() { echo "== $(date -u +%H:%M:%S) $1"; }
if [ ! -e "$D/slabs.txt" ]; then   # the working folder as contest/adapt.py makes it. The scan is the plain one of 2.4 um, whose level 3 is read: adapt.py's change of level is for scans of 9 um, so it is taken out
    t folder; mkdir -p "$W/pkg" "$W/max"; cp "$BED/$S"* "$MAX"/tools/bench/contest/*.py "$W/pkg/"; cp -r "$MAX/tools" "$W/max/"; find "$W/max" "$W/pkg" -name "*.py" -exec sed -i 's/\r$//' {} +
    sed -i 's/{B}\/{L - 2}\//{B}\/{L}\//; s/128 << (L - 2)/128 << L >> 2/' "$W/pkg/adapt.py"; grep -q '128 << L >> 2' "$W/pkg/adapt.py" || { echo "bed: adapt.py has changed"; exit 1; }
    ROOT=$W python3 "$W/pkg/adapt.py" $S; rmdir "$D/home"; ln -s "$(full "$BED/home")" "$D/home"   # (zstd reads no file that is itself a link)
fi
cd "$D"; mkdir -p $X $B/raw3 logs; U=$(python3 -c "import json; print(json.load(open('pkg/$S.json'))['raw'])")
scan() {   # what the fibres are read from, along a map: single chunks may fail, so asked for until all are there
    for i in 1 2 3 4 5; do $P $M/onepiece.py fetch "$1" "$U" $B/raw3 3 > logs/fetch.txt 2>&1 || :; grep -q " chunks" logs/fetch.txt && break; done; tail -1 logs/fetch.txt; grep -q " chunks" logs/fetch.txt || return 1
    $P $M/surfmap.py scan "$1" $B/raw3 3 "$NT" | tail -1; $P $M/gritmask.py "$1" home $K | tail -1; $P $M/fibreslant.py "$1" "$NT" | tail -1
}
if [ "$WHAT" = first ]; then
    t digests; for k in $K; do [ -e $X/$k.geo.npz ] || $P $M/sheetgeo.py home $X $k 8; [ -e $X/$k.rel.npy ] || $P $M/sheetrelief.py home $X $k 8; [ -e $X/$k.npz ] || $P $M/joinslabs.py digest home $X $k; [ -e $X/$k.n ] || { nice "$UW" solve $X/$k.g $X/$k.part --slot $X/$k.s --sect 128,32,8 --all 0 > logs/alone$k.log; mv $X/$k.part $X/$k.n; }; done
    t blocks; for k in $K; do [ -e $X/$k.num.npz ] || $P $M/rollpieces.py block "$UW" $X home $k -2 0 | tail -1; done
    t units; [ -e $B/u.n ] || $P $M/units.py $X $B/u $K | grep -v "  unit" | tail -3
    t "first laying"; [ -e $B/al.npz ] || { EV=3e-5 NT=$NT $P $M/laysheet.py $X home $B/u.n $B/a $K | tail -1 | cut -c1-200; $P $M/leaves.py $B/a.npz $X $B/al.npz | tail -1 | cut -c1-200; }
    [ -e $B/dirs.done ] || { t "map, scan, fibres"; NP=10 $P $M/surfmap.py map $B/al.npz $X $B/a 4 | tail -1; scan $B/a; $P $M/laysheet.py dirs $B/al.npz $B/a $X | tail -1; touch $B/dirs.done; }
    t done; exit
fi
[ "$WHAT" = arm ] && [ -n "$N" ] && [ -e $B/dirs.done ] || { echo "usage: bed.sh WORK first | bed.sh WORK arm NAME [LAYSHEET.py BRIDGE.py [LEVVOTE.so]]"; exit 2; }
um() { python3 -c 'import re, sys; t = open(sys.argv[1], encoding="utf-8").read(); print(re.sub(r"(?<![\d.])18\.724(?=e-)", "19.1920", re.sub(r"(?<![\d.])9\.362(?=e-|\b(?!um))", "9.5960", t)), end="")' "$1"; }   # a voxel is 9.596 um here: as adapt.py has it
d=$B/$N; o=$d/s; mkdir -p "$d"; um "$LS" > "$M/laysheet-$N.py"; um "$BR" > "$M/bridge-$N.py"
t "$N: second laying"; [ -e "$d/l.npz" ] || { F=$X; [ -z "$LOT" ] || { F=$d/fib; mkdir -p "$F"; $P $M/laysheet.py dirs $B/al.npz $B/a "$F" | tail -1; }; FIB=$F EV=3e-6 GW=100 NT=$NT $P "$M/laysheet-$N.py" $X home $B/u.n "$o" $K | tail -1 | cut -c1-200; $P $M/leaves.py "$o.npz" $X "$d/l.npz" | tail -1 | cut -c1-200; }
t map; NP=10 $P $M/surfmap.py map "$d/l.npz" $X "$o" 4 | tail -1; t bridges; NOTEST=1 $P "$M/bridge-$N.py" "$o" "$d/l.npz" "$NT" | tail -1; t levels; $P $M/levels.py "$o" "$d/l.npz" $X umb0.txt 10 "$NT" | tail -2
t "scan, fibres"; scan "$o"; t "steps, eight lattices together"   # one lattice alone tells bridged ground anywhere between .07 and .40
AT=0,6,12,18,24,30,36,42 NP=$NT $P $M/fibstep.py "$o" "$d/l.npz" > "$d/fibstep.txt" 2>&1 || tail -2 "$d/fibstep.txt"; grep "^all\|^trusted:\|^most likely\|^bridged" "$d/fibstep.txt"
t "$N done"
