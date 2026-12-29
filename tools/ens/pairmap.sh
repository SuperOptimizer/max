#!/bin/bash
# pairmap.sh NAME=NET.nwc: the net's maps on the hand-labelled places of 0306B and 0343 (val.lst), to set other nets' maps beside it on the very same cells (unseen.py --map). Reading only
cd /root/arm; . /root/env.sh; export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2; NET=8,48,128,256,320,320/0,1,2,2,4,3/0,0,1,1,1,0/8,384,1; mkdir -p pairmap
for a in "$@"; do n=${a%%=*} f=${a#*=}; mkdir -p pairmap/$n
for s in 20261202112005 20261223155043; do S=$(ls -d /root/scans/$s*.zarr); python3 /root/maxg/tools/ph1/unseen.py --list /root/ph2/run/val.lst $s 192 > un/pairmap-$s.lst
  flock /root/arm/card.lock env -u NWC_ACT NWC_VRAM=14000M timeout 1500 /root/maxy/out/infer $f $S/0 pairmap/$n/$(basename $S) --um 8.64 --list un/pairmap-$s.lst --p 256 --net24 $NET --out 2.4 --holes 1 --workers 6 > pairmap/$n-$s.log 2>&1 < /dev/null; tail -n 1 pairmap/$n-$s.log | cut -c1-150; done; du -sm pairmap/$n
nice python3 /root/maxg/tools/ph1/unseen.py --map pairmap/$n /root/ph2/run/val.lst pairmap/$n.bin; python3 /root/maxg/tools/ph1/unseen.py --of 0306B,0343 un/br-04.bin pairmap/$n.bin | cut -c30-220; date -u +%T; done
