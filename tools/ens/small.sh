#!/bin/bash
# small.sh NAME LIST [MORE..]: a trial of crops of 512^3 from step 9,000's save with its optimiser (docs/ink-train.md, "The trials"): as many steps as LIST has crops, half at the full rate, half falling; the changed crops as in phase 2; the weights' average over about 1,000 steps. Then the scores:
# the unseen pair against step 9,000 and E, Paris 4's boxes, and the pieces LIST-far (a slab of each set left out) beside LIST-seen, each read by step 9,000 too
n=$1 L=$2; shift 2; cd /root/ph2/run; . /root/env.sh; export NWC_STORE_BF16=40 NWC_VRAM=${VRAM:-14000M}; M=${M:-/root/maxf} D=/root/ph2/small/$n; K=$(wc -l < $L); mkdir -p $D; say() { echo "$(date -u +%H:%M:%S) $*"; }
python3 $M/tools/ph2/near.py $L mix.boxes || { say "SMALLFAILED $n held-out"; exit 2; }; python3 $M/tools/ph2/levels.py $L || { say "SMALLFAILED $n labels"; exit 2; }
[ -s $D/last.nwc ] || cp keep/s-9000.nwc $D/last.nwc; say "SMALL $n: $K crops"
for t in 1 2 3; do env -u NWC_TUNE -u NWC_SEARCH NWC_CACHE=/root/cache-b $M/out/first24t train $L $D --hold mix.boxes --async 1 --degrade /root/degrade9.bin --net24 8,48,128,256,320,320/0,1,2,2,4,3/0,0,1,1,1,0/8,384,1 --out 2.4 --dense 4.8 --p 512 --from keep/s-9000.nwc \
  --heads .2 --lr 1e-3 --hide .4 --curve .08 --workers ${WORK:-14} --steps $((9000+K)) --flat $((9000+K/2)) --stop $((9000+K)) --save 2000 --warmup 300 --ramp 9 --seed 43 --share -,0,1,1,-9000 "$@" >> $D/run.log 2>&1 && break; say "broke off: $(tail -n 2 $D/run.log | cut -c1-300)"; [ $t = 3 ] && { say "SMALLFAILED $n"; exit 1; }; sleep 3; done
ln -f $D/last.nwc /root/ph2/small/$n.nwc; say "SMALLTRAINED $n"; (flock 9; EVAL=1 bash $M/tools/ens/sc.sh $n /root/ph2/small/$n.nwc val.lst unseen
for x in far seen; do for c in s-9000:keep/s-9000.nwc $n:/root/ph2/small/$n.nwc; do bash $M/tools/ens/sc.sh $x-${c%%:*} ${c#*:} ${L%.lst}-$x.lst /root/ph2/small/un 512 0; done; done) 9> /root/ph2/small/score.lock; say "SMALLDONE $n"
