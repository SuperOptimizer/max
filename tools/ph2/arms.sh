#!/bin/bash
# arms.sh: can the net's attention be woken, and does hidden ink do it? Arms of 3,000 steps on windows of 512^3 of Paris 4's dense map from step 9,000 of phase 1, the same crops and seed: plain; hide (.4 of the windows' ink and blank hidden in
# places); even (hidden too, the attention begun anew and added to maps of an even size: --net24 ../8,384,1). For each: the held-out p4h boxes, the hidden places of phase 1's scored blocks and of 0306B and 0343, how far it looks (reach24), and the
# same with what the attention adds cut out (cutatt.py). In /root/ph2/run; trial/map.lst: the map's windows, trial/map.boxes: the held-out boxes
cd /root/ph2/run; . /root/env.sh; export NWC_STORE_BF16=40; M=/root/max; mkdir -p keep unseen trial; exec 9> /root/gpu.lock; flock 9
W=8,48,128,256,320,320/0,1,2,2,4,3/0,0,1,1,1,0/8,384; N=${N:-3000}; F="--degrade /root/degrade9.bin --out 2.4 --dense 4.8"
score() { for l in p4val val; do [ -s unseen/$l-$1.bin ] || { $M/out/first24 score $l.lst unseen/$l-$1.d --from keep/$1.nwc --net24 $2 $F --p 1024 --rim 32 --hide 1 > unseen/$l-$1.log 2>&1 && mv unseen/$l-$1.d/val-0.bin unseen/$l-$1.bin || { echo "ARMSFAILED score $1: $(tail -2 unseen/$l-$1.log)"; exit 1; }; }; done; }
for a in ${ARMS:-plain:0:$W:p1-9000 hide:.4:$W:p1-9000 even:.4:$W,1:p1-9000f}; do IFS=: read -r a h net from <<< "$a"; n=tr-$a
  [ -s keep/$n.nwc ] || { $M/out/first24 train trial/map.lst trial/$n --hold trial/map.boxes --net24 $net $F --from keep/$from.nwc --p 512 --heads .2 --lr 1e-3 --hide $h --curve .08 --workers 14 --steps $N --flat $((N*2/3)) --warmup 200 --seed 44 --save 1000 > trial/$n.log 2>&1 9>&- || { echo "ARMSFAILED $n: $(tail -2 trial/$n.log)"; exit 1; }; cp trial/$n/last.nwc keep/$n.nwc; }
  echo "$(date -u +%H:%M) $n: $(grep '^step' trial/$n.log | tail -1)"
  [ -s keep/$n-noatt.nwc ] || python3 $M/tools/ph2/cutatt.py keep/$n.nwc keep/$n > /dev/null
  for k in $n $n-noatt; do [ -s look-$k.txt ] || bash $M/tools/ph1/ev.sh $k keep/$k.nwc $net > look-$k.txt 2>&1; grep "^$k " look-$k.txt; score $k $net; done
  NET=$net bash rch.sh $n $M
done
echo "== p4h: hide less plain, even less hide"; python3 $M/tools/ph2/p4pair.py tr-plain tr-hide; python3 $M/tools/ph2/p4pair.py tr-hide tr-even
for l in p4val val; do for h in "" --h; do echo "== $l ${h:-open}"; python3 $M/tools/ph1/unseen.py $h $(for a in plain hide even; do echo unseen/$l-tr-$a.bin; done); for a in plain hide even; do echo "-- $a and its attention cut"; python3 $M/tools/ph1/unseen.py $h unseen/$l-tr-$a.bin unseen/$l-tr-$a-noatt.bin | grep noatt; done; done; done
echo ARMSDONE
