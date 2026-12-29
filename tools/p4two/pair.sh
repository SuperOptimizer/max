#!/bin/bash
# pair.sh A|B..: Paris 4 seen in one scan or in three (the rule: docs/ink3d.md): 2,400 steps on from phase 2's save of 9,000, the same papyrus in the same order, 1,200 at the full rate and 1,200 falling; then the two unseen scrolls and p4h. In /root/ph2/run
cd /root/ph2/run; . /root/env.sh; export NWC_STORE_BF16=40 NWC_VRAM=30000M; M=/root/max; F=$M/out/first24p NET=8,48,128,256,320,320/0,1,2,2,4,3/0,0,1,1,1,0/8,384,1; D="--degrade /root/degrade9.bin --net24 $NET --out 2.4 --dense 4.8 --p 1024"
room() { [ "$(df -BG --output=avail /root | tail -1 | tr -dc 0-9)" -ge 10 ] || { echo "NOROOM: under 10 GB of disk free"; exit 3; }; }; room; until [ ! -e hold ]; do sleep 1; done; until [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 2000 ]; do sleep 3; done   # (room for the saves; the card alone)
say() { echo "$(date -u +%H:%M) $*"; }
for a in $*; do d=pr-$a; mkdir -p $d; [ -s keep/$d.nwc ] || { [ -s $d/last.nwc ] || cp keep/s-9000.nwc $d/last.nwc; say "ARM $a"
  $F train /root/two/pair/$a.lst $d --hold /root/two/pair/pair.boxes $D --from keep/start.nwc --heads .2 --lr 1e-3 --hide .4 --curve .08 --workers 8 --steps 11400 --flat 10200 --stop 11400 --save 600 --warmup 300 --ramp 99 --seed 43 >> $d.log 2>&1 || { say "PAIRFAILED $a: $(tail -2 $d.log)"; exit 1; }
  cp $d/last.nwc keep/$d.t && cmp $d/last.nwc keep/$d.t && mv keep/$d.t keep/$d.nwc && (cd keep && md5sum $d.nwc > $d.md5) && python3 $M/tools/ckcheck.py keep/$d.nwc | tail -1; }
  [ -s unseen/$d.bin ] || { $M/out/first24 score val.lst unseen/$d.d --from keep/$d.nwc $D --rim 32 --hide 1 > unseen/$d.log 2>&1 && mv unseen/$d.d/val-0.bin unseen/$d.bin; }
  [ -s look-$d.txt ] || { bash $M/tools/ph1/ev.sh $d keep/$d.nwc $NET > look.t 2>&1 && mv look.t look-$d.txt; }
  say "ARM $a DONE: $(python3 $M/tools/ph1/unseen.py --of 0306B,0343 unseen/s-9000.bin unseen/$d.bin | tail -2 | tr -s ' ' | tr '\n' ' ') $(grep "^$d " look-$d.txt | tr -s ' ')"; done
[ ! -s unseen/pr-B.bin ] || { say "B less A"; python3 $M/tools/ph1/unseen.py --of 0306B,0343 unseen/pr-A.bin unseen/pr-B.bin | tail -4; }; say PAIRDONE $*
