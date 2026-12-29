#!/bin/bash
# watch.sh [HOURS]: checks every strip that is written into list.txt beside this folder, one after another, and waits for more; ends after HOURS (12) or when a file "stop" is there.
#   NAME=X.map,CENTRE.txt   a strip on this machine as it was laid and flattened (X.map.json beside it: {"scan": "https://.../SCAN.zarr/0"})
#   NAME=https://...        a published strip
# out/NAME: table.json, log.txt, boxes.tsv, pic/, marks/, imp.u32.zst (the map of impossible ground), rank.txt (beside the other strips); then DONE or FAILED
B=$(cd "$(dirname "$0")/.." && pwd); cd "$B" || exit 1; exec 9> watch.lock; flock -n 9 || { echo "another one runs"; exit 1; }
export GEOBIN=$B/geocheck SCANLIB=$B/scan.so NT=${NT:-6} NET=24 GEOTIDY=1 GEOSHM=/dev/shm/geocheck OMP_NUM_THREADS=2; NEED=${NEED:-20000}; mkdir -p out; touch list.txt; end=$((SECONDS + ${1:-12} * 3600)); free_() { df -m "$B" | awk 'NR==2 {print $4}'; }
while [ $SECONDS -lt $end ] && [ ! -e stop ]; do a=
 while read -r l; do n=${l%%=*}; [ -z "$n" ] || [ -e out/$n/DONE ] || [ -e out/$n/FAILED ] || { a=$l; break; }; done < list.txt; [ -n "$a" ] || { sleep 20; continue; }
 n=${a%%=*}; u=${a#*=}; mkdir -p out/$n $n; [ $(free_) -ge $NEED ] || { echo "$(date -u +%T) $n: disk short, waiting"; until [ $(free_) -ge $NEED ]; do sleep 60; done; }
 echo "$(date -u +%T) $n begins"; ok=1; case $u in *.map,*) v="${u//,/ }";; *) v=$u;; esac; : > $n.log
 python3 src/geocheck.py prep $n $v >> $n.log 2>&1 && rm -f $n/unroll.map || ok=
 for k in scan thick match points geo left table totals pictures; do [ -n "$ok" ] || break; python3 src/geocheck.py $k $n >> $n.log 2>&1 || ok=; [ $k != geo ] || python3 src/slice.py $n $n/slices.png >> $n.log 2>&1; done
 cp $n.log out/$n/log.txt; if [ -n "$ok" ]; then cp $n/*.json $n/slices.png $n/boxes.tsv $n/thick.f4 out/$n/; cp -r $n/pic $n/marks out/$n/; zstd -q -f -T4 -5 $n/impossible.u32 -o out/$n/imp.u32.zst; python3 src/ranks.py out/$n/table.json out/*/table.json > out/$n/rank.txt 2>&1; touch out/$n/DONE; else touch out/$n/FAILED; echo "$n FAILED: $(tail -n 1 $n.log | cut -c1-200)"; fi
 for f in xyz.i4 imp.u32 impossible.u32 turn.f4 unroll.map g.u8 ct.u8 sct.u8 coh.u8 tilt.u8 sthick.u8 smax.u8 su.i8 sv.i8 left.f4 left.u8 more.u8 flip.u8 cuts.u32; do rm -f $n/$f; done; rm -f /dev/shm/geocheck-xyz.i4 /dev/shm/geocheck-imp.u32 /dev/shm/geocheck-turn.f4
 echo "$(date -u +%T) $n done: $(grep "^ALL" $n.log | tail -n 1) $(tail -n 1 out/$n/rank.txt 2> /dev/null)"
done; echo WATCHDONE
