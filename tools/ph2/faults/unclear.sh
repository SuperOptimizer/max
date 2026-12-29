#!/bin/bash
# bt.sh NAME=CKPT..: the nets' raw answers on a2e8's windows of 1756P and 0139 (coarse), then bt.py
. /root/env.sh; export NWC_STORE_BF16=40 NWC_VRAM=30000M; M=/root/maxd; X=
for a in "$@"; do n=${a%%=*} c=${a#*=}; X="$X $n"; for s in PHerc1756p.20261205132653:8.139 P139r.20261223220525:9.362; do u=${s#*:} s=${s%:*}; i=${s##*.}; d=/root/bt/$n/$s; [ -e $d/done ] && continue; mkdir -p $d
  $M/out/infer $c $(ls -d /root/scans/$i-*.zarr | head -1)/0 none --um $u --p 256 --raw $d --at /root/bt/$s.at --holes 1 --workers 8 --net24 8,48,128,256,320,320/0,1,2,2,4,3/0,0,1,1,1,0/8,384,1 --out 2.4 > $d.log 2>&1 < /dev/null && touch $d/done || echo "BTFAILED $n $s $(tail -1 $d.log)"; done; done
nice python3 /root/bt/bt.py $X; echo BTDONE
