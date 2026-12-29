#!/bin/bash
# look306.sh NAME CKPT: 0306B's 157 windows by a save of the 2.4 um net through infer, then its line: against the teachers' maps (sheet306.py), paired with step 9,000's (s9/). A minute of card time; the windows are deleted after
cd /root/ph2/gap; . /root/env.sh; export NWC_STORE_BF16=40 NWC_VRAM=15000M; n=$1; s=20261202112005-8.640um-1.2m-116keV-vctomo-pag1000-masked.zarr; mkdir -p $n/$s
nice -n 10 /root/ph/out/infer $2 /root/scans/$s/0 $n/none --um 8.64 --p 256 --raw $n/$s --at at/$s.at --holes 1 --workers 6 --net24 8,48,128,256,320,320/0,1,2,2,4,3/0,0,1,1,1,0/8,384,1 --out 2.4 > $n.log 2>&1 < /dev/null || { echo "LOOK306FAILED $(tail -1 $n.log)"; exit 1; }
nice -n 15 python3 ${M:-/root/maxg}/tools/ens/sheet306.py score p306pts.npz step-9000=s9 $n=$n; [ $n = a02 ] || rm -r $n
