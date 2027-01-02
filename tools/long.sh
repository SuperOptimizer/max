#!/bin/bash
# long.sh ITEMS STEPS [OPTIONS]: (on the ink machine) the long run ink-l1 of docs/ink3d.md; it goes on from its last.nwc if there is one, with whatever list it is given. A copy of last.nwc is kept every 10,000 steps
. /root/env.sh; cd /root/max; I=$1 N=$2; shift 2; [ -e /root/memgap ] && bash /root/max/tools/memgap.sh; o=/root/runs/ink-l1; mkdir -p $o/keep
echo "$(date) start, $I $(md5sum < $I | cut -c1-8), $N steps, $*, from step $(tail -1 $o/train.tsv 2>/dev/null | cut -f1)" >> $o/starts.log
( while sleep 60; do s=$(tail -1 $o/train.tsv 2>/dev/null | cut -f1); case $s in ''|*[!0-9]*) continue;; esac; k=$((s / 10000 * 10000)); [ $k -gt 0 ] && [ ! -f $o/keep/$k.nwc ] && [ $s -ge $((k + 100)) ] && cp $o/last.nwc $o/keep/$k.t && mv $o/keep/$k.t $o/keep/$k.nwc; done ) & w=$!
PX_TRIES=1 out/train $I $o --p 192 --steps $N --lr 3e-4 --warmup 500 --save 2000 --target mean --ema .9995 --workers 28 --cache 40 --degrade /root/degrade9.bin \
  --from /root/armC-final.nwc --seed 2 --skip 160000 --clip 10 --clipk 4 --val /root/lab/val.tsv --valevery 10000 --valn 160 "$@" >> /root/ink-l1.log 2>&1
rc=$?; echo "$(date) exit $rc, step $(tail -1 $o/train.tsv | cut -f1)" >> $o/starts.log; kill $w
