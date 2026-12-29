#!/bin/bash
# arms.sh (on the ink machine, from max/): from p4-1's last net (/root/p4-1-final.nwc, set aside by hand: it was stopped at step 100,000), the four arms of docs/ink3d.md one after the other:
# A the mix, B without the teachers' maps, C without clipping, D from nothing. /root/lab/items-A.tsv, items-B.tsv, val.tsv; an arm that is done is not run again, one that was cut goes on.
. /root/env.sh
[ -f /root/p4-1-final.nwc ] && [ -f /root/lab/ready ] || { echo "no start net or no sets: no arm started"; exit 1; }
arm() { n=$1 it=$2; shift 2; o=/root/runs/arm-$n
  [ "$(tail -1 $o/train.tsv 2>/dev/null | cut -f1)" = 10000 ] && return
  echo "$(date) arm $n"; out/train /root/lab/items-$it.tsv $o --p 192 --steps 10000 --lr 3e-4 --warmup 500 --save 2500 --target mean --ema .9995 --workers 32 --cache 24 --degrade /root/degrade9.bin \
    --val /root/lab/val.tsv --valevery 2500 --valn 160 "$@" > /root/arm-$n.log 2>&1 || echo "arm $n FAILED"; }
S="--from /root/p4-1-final.nwc --skip 146800"
arm A A $S --clip 1; arm B B $S --clip 1; arm C A $S; arm D A --clip 1
echo "$(date) arms done"
