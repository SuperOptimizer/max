#!/bin/bash
# elsewhere.sh NAME CKPT: what a save does on papyri it was not taught here: the unseen pair (0306B, 0343; 223 places) and Paris 4's held-out boxes, against the long run's last save
n=$1 c=$(readlink -f $2); . /root/env.sh; NET=8,48,128,256,320,320/0,1,2,2,4,3/0,0,1,1,1,0/8,384,1; export PYTHONDONTWRITEBYTECODE=1 VRAM=${VRAM:-12000M}; U=/root/arm/un; mkdir -p $U
M=/root/maxg bash /root/maxg/tools/ens/sc.sh $n $c val.lst $U 1024 32; cd /root/ph2/run
echo "PAIR $n less $(basename ${REF:-big-07} .bin)"; python3 /root/maxg/tools/ph1/unseen.py --of 0306B,0343 ${REF:-/root/ph2/long/un/big-07.bin} $U/$n.bin | tail -4 | cut -c30-
ONLY=1 NWC_VRAM=$VRAM bash /root/maxg/tools/ph1/ev.sh $n $c $NET > $U/look-$n.txt 2>&1; echo "P4H $n: $(tail -n 1 $U/look-$n.txt)"; echo "P4H last save: $(tail -n 1 /root/ph2/long/un/look-07.txt)"; CONTROL=c0 python3 /root/arm/profile4.py av807 c0 d0c $n 2>&1; echo "ELSEWHERE $n"
