#!/bin/sh
# freestore.sh: as autoup.py gets boxes of these lists public, compares them with the store (storecheck.py) and adds them to strips/store-may-go-29Dec-1.tsv; ends when all are done or after 3 h
cd ~/inkgen/atlas; O=strips/store-may-go-29Dec-1.tsv; P=representations/predictions/ink/reader-v3-v4-studio-max-unroll-20261228; last=""
for k in $(seq 1 180); do
 now=$(grep "boxes public" strips/autoup.log | grep -E " (0125|1451|0175A) " | tail -1)
 if [ "$now" != "$last" ]; then last="$now"; rm -f strips/store-may-go-29Dec-1.tsv.left
  venv/Scripts/python.exe -u strips/storecheck.py $O p0125ink=PHerc0125/$P-vctomo p1451ink=PHerc1451/$P p0175aink=PHerc0175A/$P >> strips/freestore.log 2>&1
  echo "$(date -u +%H:%M) after: $now; list has $(wc -l < $O) results" >> strips/freestore.log
  [ "$(grep -c p0125ink $O)" -ge 113 ] && [ "$(grep -c p1451ink $O)" -ge 93 ] && [ "$(grep -c p0175aink $O)" -ge 157 ] && break; fi
 sleep 60; done
