#!/bin/bash
# pair16.sh: does keeping the maps of 40 MB and more in bf16 cost this net anything? windows of 512^3 of the mix, one start, one seed, the same crops: with (40) and without; the rule stands in docs/ink3d.md
cd /root/ph2/run; . /root/env.sh; M=/root/max; NET=8,48,128,256,320,320/0,1,2,2,4,3/0,0,1,1,1,0/8,384; mkdir -p trial
for a in s40:40 off:1000000 ; do n=st-${a%:*}; export NWC_STORE_BF16=${a#*:}
  [ -s keep/$n.nwc ] || { $M/out/first24 train mix.lst trial/$n --hold mix.boxes --degrade /root/degrade9.bin --net24 $NET --out 2.4 --dense 4.8 --p 512 --from $1 --heads .2 --lr 1e-3 --hide 0 --curve .08 --workers 14 --steps ${N:-2000} --flat $((${N:-2000}/2)) --warmup 200 --seed ${SEED:-45} --save 1000 > trial/$n.log 2>&1 || { echo "PAIRFAILED $(tail -2 trial/$n.log)"; exit 1; }; cp trial/$n/last.nwc keep/$n.nwc; }
  export NWC_STORE_BF16=40; [ -s look-$n.txt ] || bash $M/tools/ph1/ev.sh $n keep/$n.nwc $NET > look-$n.txt 2>&1; echo "$n $(grep "^$n " look-$n.txt)"
done
python3 $M/tools/ph2/p4pair.py st-off st-s40; echo PAIRDONE
