#!/bin/bash
# stretch.sh [ROUNDS]: Label volumes made elsewhere (Paris 3's) come with the teachers' raw mean (blank papyrus at .22 to .25); this keeps the stretched one of each (softmap.py) in /root/lab/s/DIR/NAME.zarr, with NAME.zarr.txt once it is whole. Lists name only those.
# A raw volume is taken when nothing in it has changed for three minutes, and again when something changes later (holdout.py and holdrest.py blank in them). Levels: .26 .71 (maps read on the old scans), DIR/levels for others (.276 .760 for maps read on a vctomo scan). (ATLAS' 30 volumes went through it once: swapin.py)
cd /root/maxf; export JOBS=${JOBS:-6}; r=0
while :; do
  for v in ${ONLY:-/root/lab/p3*/*.zarr /root/lab/u[0-9]*/*.zarr}; do case $v in *-c8.zarr|*'*'*) continue;; esac; k=$(basename $(dirname $v)) n=$(basename $v); o=/root/lab/s/$k/$n; mkdir -p /root/lab/s/$k
    [ -e $o.txt ] && [ -z "$(find $v -newer $o.txt -print -quit)" ] && continue; [ -n "$(find $v -mmin -3 -print -quit)" ] && continue
    touch $o.new; rm -rf $o.part; if nice python3 tools/softmap.py $v $o.part $(cat /root/lab/$k/levels 2> /dev/null || echo .26 .71) > $o.t 2>&1; then [ -e $v/.zattrs ] && cp $v/.zattrs $o.part/; rm -rf $o; mv $o.part $o; touch -r $o.new $o.t; mv $o.t $o.txt; echo "$(date -u +%H:%M:%S) $n $(cut -d';' -f2- $o.txt)"; else echo "$(date -u +%H:%M:%S) NOT YET $n: $(tail -n 1 $o.t | cut -c1-120)"; fi; rm -f $o.new
  done; r=$((r+1)); [ "$r" = "$1" ] && break; sleep 60
done
