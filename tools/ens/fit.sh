#!/bin/bash
# fit.sh NAME LIST STEPS [MORE..]: does the net learn a few fixed crops of 512^3 by heart (docs/ink-train.md, "FIT")? From step 9,000's save, the crops as score reads them, no change of any kind; scored on themselves every 1,000 steps
n=$1 L=$2 K=$3; shift 3; cd /root/ph2/run; . /root/env.sh; export NWC_STORE_BF16=40 NWC_VRAM=${VRAM:-14000M}; M=/root/maxf D=/root/ph2/fit/$n; mkdir -p $D; w=$(wc -l < $L)
python3 $M/tools/ph2/near.py $L mix.boxes || { echo FITFAILED held-out; exit 2; }
env -u NWC_TUNE -u NWC_SEARCH NWC_CACHE=/root/cache-b $M/out/first24t train $L $D --hold mix.boxes --async 1 --net24 8,48,128,256,320,320/0,1,2,2,4,3/0,0,1,1,1,0/8,384,1 --out 2.4 --dense 4.8 --p 512 --from keep/s-9000.nwc \
  --fixed $w --plain 1 --stretch 0 --blur 0 --cut 0 --hide 0 --curve 0 --heads .2 --lr 1e-3 --workers 14 --steps $((9000+K)) --flat $((9000+K*3/4)) --save 1000 --warmup 300 --ramp 99 --seed 43 --val $L --valn $w --valevery 1000 "$@" > $D/run.log 2>&1 && echo "FITDONE $n" || echo "FITFAILED $n $(tail -n 2 $D/run.log | cut -c1-300)"
