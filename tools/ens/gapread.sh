#!/bin/bash
# gapread.sh NAME CKPT NET24|- [SG..]: the 223 places of the unseen pair by a net through infer (scan to 9.6 um, then up), whole windows kept: NAME/ and NAME.bin; with SG also from tiles blurred by SG voxels (blurt.py; SG 0 must give the same bytes as the scan itself): NAME-SG/, NAME-SG.bin. NET24 "-": a net of 9.6 um.
# In $GAP (/root/ph2/gap); LST the list. The tiles (57 MB a place and SG) stay in bz/ for the next net: delete them after
cd ${GAP:-/root/ph2/gap}; . /root/env.sh; M=${M:-/root/maxg}; L=${LST:-/root/ph2/run/val.lst}; I=${INFER:-/root/ph/out/infer}; W=/root/ph2/run/whyr.py; n=$1 c=$2 N=$3; shift 3
if [ "$N" = - ]; then N=; export NWC_STORE_BF16=0.1 NWC_VRAM=12000M; else N="--net24 $N --out 2.4"; export NWC_STORE_BF16=40 NWC_VRAM=15000M; fi
[ -s at/scans.tsv ] || python3 $W at $L at
rd() { while IFS='	' read -r ct um s; do mkdir -p $1/$s; nice -n 10 $I $c $ct $1/none --um $um --p 256 --raw $1/$s --at $2/$s.at --holes 1 --workers 6 $N 2>&1 < /dev/null | tail -1 | cut -c1-160; done < $2/scans.tsv; nice -n 15 python3 $W rec $L $1 $1.bin | tail -c 40; }
rd $n at; for g in $*; do [ -s bz/$g.d/scans.tsv ] || OMP_NUM_THREADS=1 nice -n 15 python3 $M/tools/ens/blurt.py $L bz $g; rd $n-$g bz/$g.d; done; echo GAPREAD
