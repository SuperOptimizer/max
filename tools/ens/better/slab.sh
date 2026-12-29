#!/bin/bash
# slab.sh NAME=CKPT[=NET] ..: nets on a slab of PHerc0358's strip that the arms' own lists keep 3 mm away from (j358.lst: 80 windows, z 4600 to 5400; our readers' labels, ink over .5 against blank) -> $OUT/NAME-358.bin (handtwo.py with NAMES=0358)
cd /root/arm/hand; . /root/env.sh; export PYTHONDONTWRITEBYTECODE=1; M=/root/maxb; python3 $M/tools/ph2/havit.py ../j358.lst | tail -n 1
for a in "$@"; do IFS== read n c NET <<< "$a"; [ -f $c ] || { echo "SLABFAILED no $c"; exit 1; }; rm -rf $n.s
  NWC_STORE_BF16=40 NWC_VRAM=${RVRAM:-15000M} $M/out/first24 score ../j358.lst $n.s --from $c --degrade /root/degrade9.bin --net24 ${NET:-8,48,128,256,320,320/0,1,2,2,4,3/0,0,1,1,1,0/8,384,1} --out 2.4 --dense 4.8 --p 512 --rim 32 > $n-358.log 2>&1 && mv $n.s/val-0.bin $OUT/$n-358.bin || { echo "SLABFAILED $n $(tail -n 1 $n-358.log | cut -c1-300)"; exit 1; }; grep "ink above" $n-358.log | cut -c1-130 | sed "s/^/$n /"; done
