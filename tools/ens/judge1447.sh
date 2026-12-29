#!/bin/bash
# judge1447.sh [NAME=NET.nwc ..]: PHerc1447's ground right under its bar (z 15,400 to 16,071; HELDOUT volumes of 28 December, the readers' mean, core side), never taught; the lower strip was taught up to z 15,394: "taught below, read just above" on a scroll this net has seen much of. Points at least 3 mm from every taught crop, none beside a flat slip; the nets named are read there (topread.sh)
cd /root/arm; . /root/env.sh; J=/root/lab/j1447 M=/root/lab/u1447; mkdir -p $M; U=https://dl.ash2txt.org/community-uploads/forrest/volcomp/PHerc1447/segments/max-unroll-20261227-vctomo-RESERVED/map
if [ ! -s top/s1447.npz ]; then [ -s $M/unroll.map ] || { for i in 0 1 2 3 4 5 6; do curl -sf -A curl/8 $U/unroll.map.0$i || exit 1; done > $M/unroll.t && mv $M/unroll.t $M/unroll.map; }
  for f in $J/*.tar.zst; do zstd -dcq --long=31 $f | tar xf - -C $J --no-same-owner --wildcards '*HELDOUT-TOP.tar'; done; for t in $(find $J -name '*HELDOUT-TOP.tar'); do tar xf $t -C $J --no-same-owner; done; find $J -maxdepth 2 -name '*.zarr' | head -3; echo "$(date -u +%T) unpacked"
  S=$(ls -d /root/scans/20261223155235-*.zarr); printf '%s %s %s\n' PHerc1447 20261223155235 8.64 > top/s1447.where; cat top/c306.where
  OUT=p6/flat/flat-1447R.json RIM=3000 SCANS=20261223155235:1 PAST=$(ls /root/ph2/long/big-*.lst long2/part-0[0-7].lst | tr '\n' ',') nice python3 toppts.py $M/unroll.map 15400-16071 $J top/s1447.npz 8.64 ${PART:-.4} || exit 1; fi
[ $# -gt 0 ] && bash topread.sh s1447 "$@"; echo "$(date -u +%T) JUDGE1447DONE"
