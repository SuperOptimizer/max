#!/bin/bash
# sc.sh NAME CKPT LIST OUTDIR [P 1024] [RIM 32]: first24 score of a save on a list -> OUTDIR/NAME.bin (records) and NAME.log; EVAL=1: against step 9,000 on the unseen pair and Paris 4's boxes too
n=$1 c=$2 L=$3 o=$4 p=${5:-1024} r=${6:-32}; M=${M:-/root/maxf}; cd /root/ph2/run; . /root/env.sh; export NWC_STORE_BF16=40 NWC_VRAM=${VRAM:-15000M}; mkdir -p $o; NET=8,48,128,256,320,320/0,1,2,2,4,3/0,0,1,1,1,0/8,384,1
[ -s $o/$n.bin ] || { $M/out/first24 score $L $o/$n.d --from $c --degrade /root/degrade9.bin --net24 $NET --out 2.4 --dense 4.8 --p $p --rim $r --hide 1 > $o/$n.log 2>&1 && mv $o/$n.d/val-0.bin $o/$n.bin || { echo "SCFAILED $n $(tail -n 1 $o/$n.log | cut -c1-200)"; exit 1; }; }
[ -n "$EVAL" ] && { U="python3 $M/tools/ph1/unseen.py --of 0306B,0343"; for b in ${AGAINST:-s-9000 pr-E}; do echo "$n less $b"; $U unseen/$b.bin $o/$n.bin | tail -4 | cut -c30-; done; ONLY=1 bash $M/tools/ph1/ev.sh $n $c $NET > $o/look-$n.txt 2>&1; tail -n 1 $o/look-$n.txt; }
echo "SCDONE $n"
