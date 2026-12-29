#!/bin/sh
# watchp4h.sh RUN (on the ink machine, from max/): scores each new checkpoint of /root/runs/RUN on p4h: /root/eval/RUN-STEP.txt, and a line an input in
# /root/runs/RUN/p4h.tsv (step, name, p4h.py's columns). To follow the run by: the checkpoint reported is the last one, not the best of these
R=$1; O=
while :; do
  n=$(md5sum < /root/runs/$R/last.nwc 2>/dev/null)
  if [ -f /root/runs/$R/last.nwc ] && [ "$n" != "$O" ]; then
    cp /root/runs/$R/last.nwc /root/watch.nwc; s=$(tail -1 /root/runs/$R/train.tsv | cut -f1)
    sh tools/evalp4h.sh /root/watch.nwc "$R-$s" > /dev/null 2>> /root/watchp4h.err && tail -2 "/root/eval/$R-$s.txt" | sed "s/^/$s	/" >> /root/runs/$R/p4h.tsv
    O=$n
  fi
  sleep 60
done
