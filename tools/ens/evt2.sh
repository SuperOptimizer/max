#!/bin/bash
# evt2.sh SECONDS: what is new in the trials' logs, a line each; an arm that stands still, short memory or disk
e=$(($(date +%s)+$1)); s=/root/evt/seen2; touch $s; w=0
while [ $(date +%s) -lt $e ]; do
  { grep -HE "SMALL|MEAN|AT5|less |broke|FAILED|DONE|^S-|REFUSED|PART |mean of|STARTED|BIGSTOP|under the line|^big-|plan changed" /root/ph2/small/*.log /root/ph2/long/bigrun.log /root/ph2/long/roll.log /root/ph2/startlong.log /root/ph2/long/un/loss-*.txt /root/ph2/fit/oth.log /root/ph2/tr/*.log /root/sh/stretch.log /root/ph2/plan2.log /root/ph2/night.log; } 2> /dev/null | sed 's|^/root/ph2/||' | cut -c1-220 | grep -vxFf $s > /root/evt/new2
  [ -s /root/evt/new2 ] && { cat /root/evt/new2; cat /root/evt/new2 >> $s; }
  for t in /root/ph2/small/S-*/train.tsv /root/ph2/tr/*/train.tsv; do [ -e $t ] || continue; d=$(dirname $t); n=$(basename $d); grep -q "SMALLTRAINED $n\|TRAINED $n" /root/ph2/small/*.log /root/ph2/tr/*.log 2> /dev/null && continue; [ $(($(date +%s)-$(stat -c %Y $t))) -gt 240 ] && { [ $w -lt $(date +%s) ] && echo "STANDS STILL: $n" && w=$(($(date +%s)+600)); }; done
  t=/root/ph2/long/run/train.tsv; [ -e $t ] && ! grep -qE "BIGDONE|BIGSTOP|BIGFAILED" /root/ph2/long/bigrun.log && [ $(($(date +%s)-$(stat -c %Y $t))) -gt 1500 ] && [ $w -lt $(date +%s) ] && { echo "STANDS STILL: the long run"; w=$(($(date +%s)+900)); }
  f=$(awk '/MemAvailable/{print int($2/1e6)}' /proc/meminfo); [ $f -lt 12 ] && echo "SHORT OF MEMORY: $f GB"; k=$(df -BG --output=avail /root | tail -1 | tr -dc 0-9); [ $k -lt 38 ] && echo "SHORT OF DISK: $k GB"; sleep 15
done
