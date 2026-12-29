#!/bin/bash
# handdeep.sh NAME=NET.nwc ..: the hands' labels on PHerc0306B and 0343 read at the depth where each net itself answers best (28 December: how much of a net's loss is the reading?). The judge takes the largest answer within 4 voxels of the surface; here also narrower windows at every depth, chosen on one half of the places and read on the other, both ways round. Beside the rule, not in it. Leaves deep/NAME-SCROLL.npz
cd /root/arm; . /root/env.sh; export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2; NET=8,48,128,256,320,320/0,1,2,2,4,3/0,0,1,1,1,0/8,384,1; mkdir -p deep; L=
for a in "$@"; do n=${a%%=*} f=${a#*=}; m=deep/m-$n; mkdir -p $m
  [ -s deep/$n-chen343.npz ] || { for s in 20261202112005 20261223155043; do S=$(ls -d /root/scans/$s*.zarr); flock card.lock env -u NWC_ACT NWC_VRAM=14000M timeout 1500 /root/maxy/out/infer $f $S/0 $m/$(basename $S) --um 8.64 --list un/pairmap-$s.lst --p 256 --net24 $NET --out 2.4 --holes 1 --workers 8 > $m.log 2>&1 < /dev/null || { echo "HANDDEEP FAILED $n"; continue 2; }; done
    while IFS=$'\t' read s g w r; do SAVE=deep/$n-$s.npz nice python3 ceilflat.py /root/ph2/run/val.lst /root/lab/set $m "ceil/$g%$w$r" > deep/$n-$s.txt 2>&1 < /dev/null; done < ceil/new.txt; rm -r $m; }; L="$L $n"; done
python3 handdeep.py $L
