#!/bin/bash
# reprep.sh K: part K's list drawn again (all.tsv, SHARE or KINDS changed), as contrun.sh's prep does it; part-K.ok only at the end
cd /root/arm/long2; . /root/env.sh; export PYTHONDONTWRITEBYTECODE=1 SCANS=/root/scans VOLGET=/root/scans; k=$(printf %02d $1); say() { echo "$(date -u +%H:%M:%S) $*"; }; free() { df --output=avail -BG /root | tail -1 | tr -dc 0-9; }
rm -f part-$k.ok; [ -s part-$k.lst ] && mv part-$k.lst was-$k.lst; rm -f n-$k.lst
bash mk.sh $1 37500 > prep-$k.log 2>&1 || { grep -q "lack chunks" prep-$k.log || { say "REPREPFAILED $k $(tail -n 1 prep-$k.log | cut -c1-300)"; exit 1; }
  nice python3 /root/maxn/tools/ph2/fetch.py n-$k.lst.missing/list.tsv 24 > fetch-$k.log 2>&1 & f=$!; while kill -0 $f 2> /dev/null; do [ $(free) -lt 20 ] && { kill $f; say "REPREPFAILED $k: the disk has $(free) GB left"; exit 1; }; sleep 2; done; wait $f; bash mk.sh $1 37500 >> prep-$k.log 2>&1; }
[ -s part-$k.lst ] && touch part-$k.ok && say "REPREP $(tail -n 1 prep-$k.log | cut -c1-200); $(free) GB free" || say "REPREPFAILED $k $(tail -n 1 prep-$k.log | cut -c1-300)"
