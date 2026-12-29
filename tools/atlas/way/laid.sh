#!/bin/sh
# laid.sh: runs day and night. Every line of win/spot/in/laid.tsv (ID <tab> ADDRESS of a strip that is whole on ash2txt; ID with R at its end for a reserved part) goes to lay.sh once, one after the other; laid.done says what became of it
cd ~/inkgen/atlas; L=~/win/spot/in/laid.tsv; touch $L strips/laid.done
while :; do
  tr -d '\r' < $L | while read -r i u _; do case $i in ''|\#*) continue;; esac
    grep -q "^$i " strips/laid.done && continue; s=$(date -u +%dT%H:%M); echo "$i $s begun $u" >> strips/laid.done
    r=$(sh strips/lay.sh "$i" "$u" 6 < /dev/null 2>&1 | tail -n 1 | cut -c1-200); echo "$i $(date -u +%dT%H:%M) $r" >> strips/laid.done; done
  sleep 60
done
