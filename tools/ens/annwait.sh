#!/bin/bash
# annwait.sh KK ..: annlook.sh after each part of the long run (contrun.sh), once the part's own look is written and no other reading is on the card
cd /root/arm; for k in "$@"; do until [ -s long2/look/c2-$k.txt ]; do grep -q "CONTDONE\|CONTSTOP" long2/contrun.log && { sleep 90; [ -s long2/look/c2-$k.txt ] || { echo "$(date -u +%T) ANNWAIT no look $k"; exit; }; }; sleep 5; done
  while pgrep -x infer > /dev/null; do sleep 3; done; bash annlook.sh c2$k=/root/arm/long2/keep/c2-$k.nwc; done
