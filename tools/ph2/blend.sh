#!/bin/bash
# bl.sh NAME CKPT: what blending windows gives (infer --blend, steps of 192, 128 and 64 cells of 9.6 um: 25, 50 and 75 % overlap) on p4h and the unseen scrolls; steps in each scan's voxels. In /root/ph2/run
cd /root/ph2/run; . /root/env.sh; export NWC_STORE_BF16=40 NWC_VRAM=30000M; N=$1 C=$2 I=/root/max/out/infer O="--net24 8,48,128,256,320,320/0,1,2,2,4,3/0,0,1,1,1,0/8,384,1 --out 2.4 --workers 8"; mkdir -p bl
p4() { # MODE STEP BOXES
  while IFS='	' read -r b z y x _; do case " $3 " in *" $b "*) ;; *) continue ;; esac; z=${z%.*} y=${y%.*} x=${x%.*}; d=bl/$N-p4-$1; $I $C /root/p4/ct/2 $d --um 9.6 $O --fine /root/p4h24/0 --t 64 --blend $2 $4 --box $((z-8)),$((y-8)),$((x-8)),340,340,340 2>&1 < /dev/null | grep "^infer" | tail -2 | tr '\n' ' '; echo "p4h $b $1"; done < /root/ph/data/p4h-boxes.tsv; }
un() { # MODE STEP [LIST-SUFFIX]
  for s in "0306b 20261202112005" "0343 20261223155043"; do set -- "$1" "$2" "$3" "$4" $s; v=$(ls -d /root/scans/$6*.zarr); d=bl/$N-un-$1; mkdir -p $d; [ -s bl/$5$3.list ] || python3 /root/max/tools/ph1/unseen.py --list ${3:+bl/}val$3.lst $6 64 > bl/$5$3.list
    $I $C $v/0 $d/$(basename $v) --um 8.64 $O --holes 1 --t 64 --blend $2 $4 --list bl/$5$3.list 2>&1 < /dev/null | grep "^infer" | tail -2 | tr '\n' ' '; echo "unseen $5 $1"; done
  python3 /root/max/tools/ph1/unseen.py --map $d ${3:+bl/}val$3.lst unseen/$N-bl$1.bin | tail -1 | cut -c1-200; }
"${@:3}"; echo BLDONE "${@:3}"
