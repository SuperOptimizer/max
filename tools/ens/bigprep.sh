#!/bin/bash
# bigprep.sh: when the big run's 20 label volumes are there: the list (big.py), the held-out check, every chunk at hand; then roll.sh marks the parts. Starts nothing on the card
cd /root/ph2; O=big; export SCANS=/root/scans VOLGET=/root/scans; say() { echo "$(date -u +%H:%M:%S) $*"; }
q=0; vol() { ls /root/lab/big/ens-*.txt 2>/dev/null | wc -l; }; late() { [ $(date +%s) -ge ${GO:-$(date -u -d "2026-12-27 02:54" +%s)} ] && [ $(vol) -ge ${LEAST:-8} ]; }   # (the card does not wait for the last volumes: replan.sh takes them in between two parts)
until [ "$(vol)" -ge ${N:-20} ] || [ $q -ge 60 ] || late; do ps -eo args | grep -qE "[l]ab(q)?.sh " && q=0 || q=$((q+1)); sleep 5; done   # (no builder at work for five minutes: on with what is there, the missing sets join later)
V=$(ls /root/lab/big/ens-*.txt | wc -l); say "$V of ${N:-20} volumes"; [ $V -ge ${LEAST:-8} ] || { say "BIGPREPFAILED too few volumes"; exit 1; }
(cd /root/lab/big; ls ens-*.txt) | awk -F'\t' 'NR==FNR{h[substr($0,1,length($0)-4)]=1; next} {match($2,/20[0-9][0-9][0-9][0-9][0-9][0-9][0-9][0-9][0-9][0-9][0-9][0-9]/); if(($1 "." substr($2,RSTART,14)) in h) print}' - win-big.tsv > win-now.tsv; say "$(wc -l < win-now.tsv) of $(wc -l < win-big.tsv) own windows have their volume"
cd /root/maxd; cat /root/ph2/atlas/a.lst /root/ph2/atlas/m.lst > /root/ph2/atlas/am.lst; P4=$(cat /root/ph2/run/p4share 2>/dev/null || echo .10); export P4; say "Paris 4's share $P4"; KNOWN=/root/ph2/known.tsv JOBS=16 python3 tools/ens/big.py /root/ph2/win-now.tsv /root/ph2/in/shapes.json /root/lab/big /root/ph2/atlas/am.lst /root/ph2/run/mix.lst /root/ph2/run/mix.boxes /root/ph2/$O.new > /root/ph2/big.log 2>&1 || { say "BIGPREPFAILED list: $(tail -1 /root/ph2/big.log)"; exit 1; }
cd /root/ph2; [ ! -e $O ] || { say "BIGPREPFAILED $O is there already"; exit 1; }; mv $O.new $O; say "$(tail -1 big.log)"
python3 /root/maxd/tools/ph2/near.py $O/big.lst run/mix.boxes || { say "BIGPREPFAILED held-out"; exit 1; }
echo 0 > $O/now; P=$(ls $O/big-[0-9][0-9].lst | wc -l); python3 /root/maxd/tools/ph2/havit.py $O/big.lst > big.have; say "of all: $(tail -1 big.have)"; [ "$(grep -c REFUSED big.have)" = 0 ] || { say "BIGPREPFAILED $(grep REFUSED big.have | head -2)"; exit 1; }
cp /root/maxd/tools/ens/roll.sh roll.sh; ls /root/p4map/0/zarr.json > /dev/null || { say "BIGPREPFAILED no /root/p4map"; exit 1; }
KEEPL="/root/ph2/run/val.lst /root/ph2/run/hand.lst /root/ph2/run/gr/fine.lst" setsid nohup nice bash roll.sh /root/ph2/$O $P ${AHEAD:-4} >> $O/roll.log 2>&1 < /dev/null &   # (what is not here is fetched part by part, beside the training: the hand labels' and Paris 4's scans are some 200 GB more than the disk takes at once)
until [ -e $O/big-01.ok ]; do grep -q ROLLFAILED $O/roll.log && { say "BIGPREPFAILED $(tail -1 $O/roll.log)"; exit 1; }; sleep 3; done
say "BIGREADY $P parts, $(wc -l < $O/big.lst) windows, the first two at hand; $(df -h /root | tail -1)"
