#!/bin/bash
# wind24.sh: the machine of the 2.4 um winding net. 1. WSM v3 reads the places (max tools/wind/fresh96.py); the labels alone go to the store as they come. 2. what lies in v/q, one after the other, NN-name.sh, until v/q/end is there
cd /root/spot/job; J=$PWD; . dn/env.sh; export BOXPACK=/root/build/s2/out/boxpack FIT=.6 OPENBLAS_NUM_THREADS=1; W=$J/v/max/tools/wind; H=/root/spot/hold; K=/root/spot/keep; mkdir -p v/fresh $H v/q; C=${CORES:-16}; touch v/sent
send() { local k=$(($(ls $K | grep -c "^fresh-lab-") + 1)); local o=fresh-lab-$(printf %02d $k).tar; python3 v/lab.py cut v/fresh $H/$o v/sent && [ -s $H/$o ] && mv $H/$o $K/$o; cp v/fresh/log.tsv $H/fl && mv $H/fl $K/fresh-log.tsv; true; }
# the 2.4 um views (v/fine96.py; public scans, .017 GB each): of the old boxes as soon as they are here, then of the new ones as they are made
views() { until [ -s v/fine-old.lst ] && [ $(ls v/old 2> /dev/null | wc -l) -ge 2000 ]; do sleep 10; done; sleep 60; grep "/v/old/" v/fine-old.lst > v/vold.lst; until nice -n 10 python3 v/fine96.py v/vold.lst fine 6 60; do sleep 30; done; : > v/views-old.done
  while :; do local d=0; [ ! -e v/read.done ] || d=1; ls v/fresh/*.syn 2> /dev/null | sed "s#^#$J/#" > v/vnew.lst; [ ! -s v/vnew.lst ] || nice -n 10 python3 v/fine96.py v/vnew.lst fine 6 60; [ $d = 0 ] || { : > v/views-new.done; return; }; sleep 240; done; }
views > v/views.log 2>&1 &
if [ ! -e v/read.done ]; then
  for i in 1 2 3; do
    nice -n 2 python3 -W ignore $W/fresh96.py run v/places.tsv v/fresh --batch 48 --workers $((C * 6 / 10)) --cut 8 >> v/run.log 2>&1 & P=$!; t=0
    while kill -0 $P 2> /dev/null; do sleep 30; tail -n 1 v/run.log | cut -c1-200; t=$((t + 1)); [ $((t % 60)) != 0 ] || send; done
    wait $P && { : > v/read.done; break; }; tail -n 5 v/run.log; sleep 20
  done; send; tail -n 1 v/run.log | cut -c1-300
fi
echo "the reading is through; now v/q"
while [ ! -e v/q/end ]; do
  n=$(ls v/q | grep "^[0-9].*\.sh$" | sort | while read f; do [ -e v/q/${f%.sh}.done ] || { echo $f; break; }; done)
  [ -n "$n" ] || { sleep 5; continue; }
  echo "$(date -u +%T) $n"; bash v/q/$n > v/q/${n%.sh}.log 2>&1 & P=$!; while kill -0 $P 2> /dev/null; do sleep 20; tail -n 1 v/q/${n%.sh}.log | cut -c1-170; done; wait $P; echo "$n: code $?" | tee v/q/${n%.sh}.done
done; echo "DONE wind24"
