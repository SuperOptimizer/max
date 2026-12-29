#!/bin/bash
# trial.sh START.nwc: hidden ink's trial (docs/ink-train.md, "Phase 2", 5): two arms of 3,000 steps on windows of 512^3 of Paris 4's dense map alone, from one save, the same crops, one with .4 of the windows' ink and blank hidden in places.
# Then, for each: the held-out p4h boxes (p4pair.py: paired errors), 0306B and 0343, open and hidden (unseen.py), and hidden places on phase 1's scored blocks. In /root/ph2/run; the map's windows are mix.lst's lines without labels
cd /root/ph2/run; . /root/env.sh; export NWC_STORE_BF16=40; M=/root/max; B=$M/out/first24; mkdir -p keep unseen trial
NET=8,48,128,256,320,320/0,1,2,2,4,3/0,0,1,1,1,0/8,384; D="--degrade /root/degrade9.bin --net24 $NET --out 2.4 --dense 4.8"
[ -s trial/map.lst ] || awk '$8=="-"' mix.lst > trial/map.lst; N=${N:-3000}
for a in plain:0 hide:.4; do n=tr-${a%:*} h=${a#*:}
  [ -s keep/$n.nwc ] || { $B train trial/map.lst trial/$n --hold ${BOXES:-mix.boxes} $D --from "$1" --p 512 --heads .2 --lr 1e-3 --hide $h --curve .08 --workers 14 --steps $N --flat $((N*2/3)) --warmup 200 --seed 44 --save 1000 > trial/$n.log 2>&1 || { echo "TRIALFAILED $n: $(tail -2 trial/$n.log)"; exit 1; }
    cp trial/$n/last.nwc keep/$n.nwc; }
  [ -s look-$n.txt ] || bash $M/tools/ph1/ev.sh $n keep/$n.nwc $NET > look-$n.txt 2>&1 || { echo "TRIALFAILED ev $n"; exit 1; }
  for l in ${V:-val p4val}; do [ -s $l.lst ] || continue; [ -s unseen/$l-$n.bin ] || { $B score $l.lst unseen/$l-$n.d --from keep/$n.nwc $D --p 1024 --rim 32 --hide 1 > unseen/$l-$n.log 2>&1 || { echo "TRIALFAILED score $n"; exit 1; }; mv unseen/$l-$n.d/val-0.bin unseen/$l-$n.bin; }; done
  echo "$n: $(tail -1 trial/$n.log); $(grep "^$n " look-$n.txt)"
done
python3 $M/tools/ph2/p4pair.py tr-plain tr-hide; for l in ${V:-val p4val}; do [ -s $l.lst ] || continue; echo "== $l, open"; python3 $M/tools/ph1/unseen.py unseen/$l-tr-plain.bin unseen/$l-tr-hide.bin; echo "== $l, hidden"; python3 $M/tools/ph1/unseen.py --h unseen/$l-tr-plain.bin unseen/$l-tr-hide.bin; done; echo TRIALDONE
