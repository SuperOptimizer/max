#!/bin/bash
# edge1.sh: windows side by side (infer --edge 1, one every 2.46 mm, nothing thrown away) against 25 and 50 % overlap: the 2.4 um net's m-9000 and the 9.6 um net "now", on p4h (score, false ink, seams) and on the unseen scrolls. In /root/ph2/run
cd /root/ph2/run; . /root/env.sh; P=/root/max/tools; N24="--net24 8,48,128,256,320,320/0,1,2,2,4,3/0,0,1,1,1,0/8,384,1 --out 2.4"; export NWC_ACT=bf16; mkdir -p bl
until [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 2000 ]; do sleep 1; done
p4() { d=bl/$1-p4-$2; mkdir -p $d; t0=$(date +%s); while IFS='	' read -r b z y x _; do z=${z%.*} y=${y%.*} x=${x%.*}; $3 $4 /root/p4/ct/2 $d --um 9.6 $5 --box $((z-8)),$((y-8)),$((x-8)),340,340,340 2>&1 < /dev/null | grep "^infer" | tail -1 | cut -c1-140; done < /root/ph/data/p4h-boxes.tsv; echo "$1 p4h $2 $(($(date +%s)-t0)) s"; }
un() { d=bl/$1-un-$2; mkdir -p $d; for s in "0306b 20261202112005" "0343 20261223155043"; do set -- "$1" "$2" "$3" "$4" "$5" $s; v=$(ls -d /root/scans/$7*.zarr); l=bl/$6-$2.list; [ -s $l ] || python3 $P/ph1/unseen.py --list val.lst $7 284 > $l; t0=$(date +%s)
    $3 $4 $v/0 $d/$(basename $v) --um 8.64 $5 --holes 1 --list $l 2>&1 < /dev/null | grep "^infer" | tail -1 | cut -c1-140; echo "$1 unseen $6 $2 $(($(date +%s)-t0)) s"; done; python3 $P/ph1/unseen.py --map $d val.lst unseen/$1-$2.bin | tail -1 | cut -c1-200; }
I=/root/max/out/infer-nwcc; export NWC_STORE_BF16=40 NWC_VRAM=30000M; p4 m-9000 edge $I keep/m-9000.nwc "$N24 --fine /root/p4h24/0 --t 256 --edge 1 --workers 8"; echo "EDGE24DONE"; un m-9000 edge $I keep/m-9000.nwc "$N24 --t 284 --edge 1 --workers 10"
I=/root/max/out/infer; export NWC_STORE_BF16=0.1 NWC_VRAM=12000M; p4 now edge $I keep/now.nwc "--t 256 --edge 1 --workers 8"; for D in 192 128; do p4 now $D $I keep/now.nwc "--t 64 --blend $D --workers 8"; done; p4 now one $I keep/now.nwc "--t 192 --workers 8"
un now edge $I keep/now.nwc "--t 284 --edge 1 --workers 10"; echo CARDFREE
python3 /root/ph1/p4f.py $(for d in m-9000-p4-edge now-p4-one now-p4-edge now-p4-192 now-p4-128; do echo "$d=bl/$d"; done) | tee bl/edge-p4f.txt
python3 $P/ph2/seam.py 256 24one=ev/m-9000 24edge=bl/m-9000-p4-edge 24b192=bl/m9-p4-192 24b128=bl/m9-p4-128 9one=bl/now-p4-one 9edge=bl/now-p4-edge 9b192=bl/now-p4-192 9b128=bl/now-p4-128
python3 $P/ph1/unseen.py --of 0306B,0343 unseen/m-9000.bin unseen/m-9000-edge.bin | tail -4; python3 $P/ph1/unseen.py --of 0306B,0343 why/now-val.bin unseen/now-edge.bin unseen/now-bl213.bin unseen/now-bl142.bin | tail -12; echo EDGEDONE
