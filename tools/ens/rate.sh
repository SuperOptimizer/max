#!/bin/bash
# rate.sh LIST: once S-hard and S-soft are scored, two arms side by side with the better one's targets, the same crops, the rate falling over the whole length to a hundredth, the weights averaged over 2,000 crops (--ema .9995; small.sh's --ramp 9 lets it reach that after 7,000):
# S-rate at 3e-4, a step a crop; S-eight, a step from the mean gradient of eight crops of different papyri (order8.py) at 1e-3: 3e-4 times the root of 8, as much way in an eighth of the steps
cd /root/ph2/small; L=$1; mean() { awk "/^$1 less s-9000/{g=1} g&&/MEAN/{for(i=1;i<=NF;i++) if(\$i==\"MEAN\"){print \$(i+1); exit}}" $2; }
until grep -q "^S-hard less pr-E" hard.log && grep -q "^S-soft less pr-E" soft.log && [ -n "$(mean S-hard hard.log)" ] && [ -n "$(mean S-soft soft.log)" ]; do grep -q SMALLFAILED hard.log soft.log && { echo "RATEFAILED an S arm failed"; exit 1; }; sleep 5; done
h=$(mean S-hard hard.log) s=$(mean S-soft soft.log); m=$(awk "BEGIN{print ($h>=$s)?\"hard\":\"soft\"}"); echo "$(date -u +%H:%M:%S) S-hard $h, S-soft $s: S-rate and S-eight take $m"; [ $m = hard ] && X="--sharp .15:.5" || X=
G=/root/maxg/tools/ens; python3 $G/order8.py $L ${L%.lst}8.lst; for x in far seen; do cp ${L%.lst}-$x.lst ${L%.lst}8-$x.lst; done
M=/root/maxg bash $G/small.sh S-eight ${L%.lst}8.lst $X --lr 1e-3 --flat 9000 --ema .9995 --every 8 > eight.log 2>&1 < /dev/null &
M=/root/maxg bash $G/small.sh S-rate $L $X --lr 3e-4 --flat 9000 --ema .9995 >> rate.log 2>&1 < /dev/null; wait
