#!/bin/bash
# judge24.sh: from the traces (fib24.sh) to the 2.4 um winding judge: J24/ with its boxes, windows, views, centre lines and v3's own reading. Then: read24.py read J24 CUBE CKPT NAME ..; read24.py say J24 NAME ..
set -e; cd /root/spot/job; J=$PWD; W=$J/v/max/tools/wind; D=$J/J24; mkdir -p $D; . dn/env.sh
python3 fib24/read24.py prep $D /root/out/judge24.npz /root/ct; for f in $(python3 -c "import numpy as np; print(*np.load('$D/ways24.npz')['name'])"); do [ ! -s /root/ct/$f.u8 ] || ln -sf /root/ct/$f.u8 $D/$f.u8; done
VCBOX=$J/v/max/out/vcbox python3 -W ignore $W/axes96.py $D/axes.tsv $D/box.lst --planes 14 --threads 2 | tail -1; python3 v/centres.py $D/axes.tsv $D/centre.txt
for i in 1 2 3; do nice -n 10 python3 v/fine96.py $D/box.lst $D/fine 6 30 && break; sleep 20; done | tail -1
cp $D/ways24.npz $W/ways24.npz; [ -s $D/v3.npy ] || WAYS=ways24.npz python3 -W ignore $W/judge.py v3 $D $WSM $WSMCK | cut -c1-300
tar --owner=0 --group=0 --numeric-owner --exclude='*.u8' --exclude=fine --exclude=box -cf /root/spot/hold/J24.tar J24; mv /root/spot/hold/J24.tar /root/spot/keep/J24.tar; echo "DONE judge24"
