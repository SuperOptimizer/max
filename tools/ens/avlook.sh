#!/bin/bash
# avlook.sh KK ..: after each of these parts of the long run the mean of its last eight saves (av8-KK, 2,000 crops apart) is read on the four clean judges, beside the next part's training: it stands for a branch with a falling rate (at 187,500 the two were level: -.0006 +- .0017 over the four). Chooses nothing. Against: the nets named in AGAINST (br-04 av8-04 and the start)
D=/root/arm/long2; cd $D; . /root/env.sh; export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2; say() { echo "$(date -u +%H:%M:%S) $*"; }; L=/root/arm/card.lock
for k in "$@"; do V=av8-$k n=av8$k e=$(((10#$k+1)*37500)); until [ -s look/c2-$k.txt ]; do grep -q "CONTDONE\|CONTSTOP\|CONTFAILED" contrun.log && { sleep 90; [ -s look/c2-$k.txt ] || { say "AVLOOK no look $k"; exit; }; }; sleep 3; done
  F=$(ls avg/[0-9]*.nwc | awk -v e=$e '{n=$0;gsub(/[^0-9]/,"",n);if(n+0<=e)print}' | sort | tail -n 8); nice python3 /root/maxg/tools/ph2/avg.py br/$V.nwc $F > br/$V.log 2>&1 || { say "AVLOOKFAILED $V $(tail -n 1 br/$V.log | cut -c1-200)"; continue; }
  while pgrep -x infer > /dev/null; do sleep 3; done
  REF=/root/arm/un/start.bin VRAM=14000M flock $L bash ../elsewhere.sh $V $D/br/$V.nwc > br/e-$V.txt 2>&1; for x in annlook ninelook; do LOCK=$L bash ../$x.sh $n=$D/br/$V.nwc >> br/avlook.log 2>&1; done
  for r in ${AGAINST:-br-04 av8-04 S60}; do (cd /root/ph1; python3 /root/maxg/tools/ph2/p4pair.py $r $V) > br/p4-$V-$r.txt 2>&1; done
  python3 ../stilljudge.py pair $V ${AGAINST:-br-04 av8-04 S60} > look/av8-$k.txt 2>&1; grep "^PAIR" look/av8-$k.txt | while read l; do say "$l"; done; done
