#!/bin/bash
# start.sh ARM..: phase 2's start and the form of its lowest level (docs/ink-train.md, "Start and form"): each ARM NAME:NET:SAVE (SAVE empty: from nothing) learns the run's first 2,400 windows of 1024^3 (the same for all, --hide .4, rate 1e-3, falling from 1,600 on), then: the 343 places of three scrolls it has not seen,
# with and without what the lowest level's blocks add, and the held-out p4h boxes. In /root/ph2/run (mix.lst, mix.boxes, val343.lst); M: max's folder; WK: threads
cd /root/ph2/run; . ${ENV:-/root/env.sh}; export NWC_STORE_BF16=40; M=${M:-/root/max}; B=$M/out/first24; N=${N:-2400}; mkdir -p keep un3 trial; exec 9> /root/gpu.lock; flock 9
[ -s mix-$N.lst ] || head -$N mix.lst > mix-$N.lst; D="--degrade /root/degrade9.bin --out 2.4 --dense 4.8 --p 1024"
for a in "$@"; do IFS=: read -r n net from <<< "$a"
  [ -s keep/$n.nwc ] || { $B train mix-$N.lst trial/$n --hold mix.boxes --net24 $net $D ${from:+--from keep/$from.nwc} --heads .2 --lr 1e-3 --hide .4 --curve .08 --workers ${WK:-8} --steps $N --flat $((N*2/3)) --warmup 300 --seed 43 --save 800 >> trial/$n.log 2>&1 9>&- || { echo "STARTFAILED $n: $(tail -2 trial/$n.log)"; exit 1; }; cp trial/$n/last.nwc keep/$n.nwc; }
  echo "$(date -u +%H:%M) $n: $(grep -a '^step' trial/$n.log | tail -1)"; python3 $M/tools/ph1/floor.py keep/$n.nwc 1e-3 400 1e-15 2>&1 | tail -1 | cut -c1-160
  python3 $M/tools/ph2/cutatt.py keep/$n.nwc /root/ph2/run/$n 0 > /dev/null; mv $n-notr.nwc keep/$n-cut.nwc
  for k in $n $n-cut; do [ -s un3/$k.bin ] || { $B score ${V:-val343.lst} un3/$k.d --from keep/$k.nwc --net24 $net $D --rim 32 --hide 1 > un3/$k.log 2>&1 && mv un3/$k.d/val-0.bin un3/$k.bin || { echo "STARTFAILED score $k: $(tail -2 un3/$k.log)"; exit 1; }; }; done
  rm keep/$n-cut.nwc; for h in "" --h; do python3 $M/tools/ph1/unseen.py $h un3/$n.bin un3/$n-cut.bin; done
  [ -s look-$n.txt ] || bash $M/tools/ph1/ev.sh $n /root/ph2/run/keep/$n.nwc $net > look-$n.txt 2>&1; grep "^$n " look-$n.txt; echo "ARMDONE $n"
done; echo "STARTDONE $*"
