#!/bin/bash
# arm.sh NAME LIST [WAITLOG WORD]: an arm of 2,400 windows on from phase 2's save of step 9,000, as the pair's arms ran (1,200 at the full rate, 1,200 falling, seed 43), then the two unseen scrolls against the control (pr-C, once it is there) and s-9000, p4h, and the fine windows no list came near. In /root/ph2/run
cd /root/ph2/run; . /root/env.sh; export NWC_STORE_BF16=40 NWC_VRAM=30000M; M=/root/max; a=$1 L=$2 F=$M/out/first24t NET=8,48,128,256,320,320/0,1,2,2,4,3/0,0,1,1,1,0/8,384,1; D="--degrade /root/degrade9.bin --net24 $NET --out 2.4 --dense 4.8 --p 1024"; d=pr-$a
[ -z "$3" ] || until grep -qE "$4" "$3" 2>/dev/null; do sleep 2; done
[ "$(df -BG --output=avail /root | tail -1 | tr -dc 0-9)" -ge 8 ] || { echo "NOROOM"; exit 3; }; until [ ! -e hold ]; do sleep 1; done; until [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 2000 ]; do sleep 2; done
SCANS=/root/scans python3 $M/tools/ph2/havit.py $L > $L.have || { echo "ARMFAILED $a: $(tail -1 $L.have)"; exit 2; }
say() { echo "$(date -u +%H:%M) $*"; }; mkdir -p $d; [ -s keep/$d.nwc ] || { (cd keep && md5sum -c s-9000.md5) || exit 2; [ -s $d/last.nwc ] || cp keep/s-9000.nwc $d/last.nwc; say "ARM $a"
  for t in 1 2 3; do $F train $L $d --hold mix.boxes $D --from keep/start.nwc --heads .2 --lr 1e-3 --hide .4 --curve .08 --workers 9 --steps 11400 --flat 10200 --stop 11400 --save 600 --warmup 300 --ramp 99 --seed 43 >> $d.log 2>&1 && break; say "broke off: $(tail -2 $d.log | cut -c1-300)"; [ $t = 3 ] && { say "ARMFAILED $a"; exit 1; }; sleep 3; done
  cp $d/last.nwc keep/$d.t && cmp $d/last.nwc keep/$d.t && mv keep/$d.t keep/$d.nwc && (cd keep && md5sum $d.nwc > $d.md5) && python3 $M/tools/ckcheck.py keep/$d.nwc | tail -1; }
[ -s unseen/$d.bin ] || { $M/out/first24 score val.lst unseen/$d.d --from keep/$d.nwc $D --rim 32 --hide 1 > unseen/$d.log 2>&1 && mv unseen/$d.d/val-0.bin unseen/$d.bin; }
U="python3 $M/tools/ph1/unseen.py --of 0306B,0343"; say "$a less s-9000"; $U unseen/s-9000.bin unseen/$d.bin | tail -4; [ $a = C ] || [ ! -s unseen/pr-C.bin ] || { say "$a less C"; $U unseen/pr-C.bin unseen/$d.bin | tail -4; }
[ -s look-$d.txt ] || { bash $M/tools/ph1/ev.sh $d keep/$d.nwc $NET > look.t 2>&1 && mv look.t look-$d.txt; }; grep "^$d " look-$d.txt; say "ARM $a DONE"
