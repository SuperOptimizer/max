#!/bin/bash
# blc.sh NAME CKPT [STEP..]: a 9.6 um net's windows blended (infer --blend) on the two unseen scrolls: every 213 scan voxels (1.84 mm, 25 % overlap), 142 (1.23 mm, 50 %); against its windows one by one (why/NAME-val.bin). In /root/ph2/run
cd /root/ph2/run; . /root/env.sh; export NWC_STORE_BF16=0.1 NWC_VRAM=12000M; N=$1 C=$2; shift 2; mkdir -p bl
for D in ${*:-213 142}; do d=bl/$N-un-$D; mkdir -p $d; for s in "0306b 20261202112005" "0343 20261223155043"; do set -- $s; v=$(ls -d /root/scans/$2*.zarr); [ -s bl/$1.list ] || python3 /root/max/tools/ph1/unseen.py --list val.lst $2 64 > bl/$1.list
    t0=$(date +%s); /root/max/out/infer $C $v/0 $d/$(basename $v) --um 8.64 --p 256 --workers 10 --holes 1 --t 64 --blend $D --list bl/$1.list 2>&1 < /dev/null | grep "^infer" | tail -2 | tr '\n' ' ' | cut -c1-300; echo "unseen $1 $D $(($(date +%s)-t0)) s"; done
  python3 /root/max/tools/ph1/unseen.py --map $d val.lst unseen/$N-bl$D.bin | tail -1 | cut -c1-200; done
python3 /root/max/tools/ph1/unseen.py --of 0306B,0343 why/$N-val.bin $(ls unseen/$N-bl*.bin); echo BLCDONE $N
