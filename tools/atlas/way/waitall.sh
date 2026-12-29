#!/bin/sh
# waitall.sh: ends on the next event that needs me: 0191 all drawn, the 1218 list or the mend test at its end, a failure of an ink job, a new laid strip, a tenth that is read and tested (trial.py); else after 55 minutes
cd ~/inkgen/atlas; E=~/win/spot/events.tsv; n=$(wc -l < $E); l=$(wc -l < strips/laid.done); a=$(cat strips/*/follow.log | grep -c "ALL READ"); t=$(cat strips/*/trial.log 2>/dev/null | grep -c 'LOOK at\|rows: the rest\|Error'); b=$(cat strips/*/follow.log strips/autoup.log | grep -c "Traceback\|FAULT")
for k in $(seq 1 165); do sleep 20
 r=$(tail -n +$((n+1)) $E | grep -E "	[pr][0-9a-z]+ink\b|	[pr][0-9a-z]+ink " | grep -E "failed|left out|bound|dollars"); [ -n "$r" ] && { echo "$r" | cut -c1-220; break; }
 [ "$(cat strips/*/follow.log | grep -c 'ALL READ')" != "$a" ] && { echo "a follower has ended"; grep "ALL READ" strips/*/follow.log | tail -4; break; }
 [ "$(cat strips/*/follow.log strips/autoup.log | grep -c 'Traceback\|FAULT')" != "$b" ] && { echo "follower news"; break; }
 [ "$(cat strips/*/trial.log 2>/dev/null | grep -c 'LOOK at\|rows: the rest\|Error')" != "$t" ] && { echo "a tenth is read"; tail -n 2 strips/*/trial.log | cut -c1-300; break; }
 v=$(tr -d '\r' < ~/win/spot/in/laid.tsv | while read -r i u _; do case $i in ''|\#*) continue;; esac; grep -q "^$i .*$u\$" strips/laid.done strips/laid.again 2>/dev/null || grep -q "^$i " strips/laid.done && ! grep -qs "$u" strips/laid.done strips/laid.again && echo "$i $u"; done); [ -n "$v" ] && { echo "laid again, laid.sh passes it over (by hand; then into strips/laid.again): $v"; break; }
 [ "$(wc -l < strips/laid.done)" != "$l" ] && { tail -n 2 strips/laid.done; break; }

done; date -u +%H:%M; for j in $(ls -t ~/win/spot/jobs | grep -E "^[pr][0-9a-z]+ink$" | head -8); do echo $j $(cat ~/win/spot/jobs/$j/done.tsv 2>/dev/null | wc -l); done
