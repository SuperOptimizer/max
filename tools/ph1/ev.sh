#!/bin/bash
# ev.sh NAME CKPT [NET24]: a net's ink on the held-out p4h boxes, from the 2.4 um scan (NET24 given: first24's, answering at 2.4 um) or from its 9.6 um level (the present net), then p4f.py with all there is (ONLY=1: with this one).
# EV="--p 128 --t 96": windows of 512^3 at 2.4 um (a net that has seen no larger ones: "s1", the gate's); else 1024^3
H=$(cd "$(dirname "$0")" && pwd); cd /root/ph1; . /root/env.sh; [ ! -d /root/t1 ] || export NWC_CACHE=/root/t1/cache; export NWC_STORE_BF16=${NWC_STORE_BF16:-0.1}; mkdir -p ev; [ "$1" = s1 ] && EV="--p 128 --t 96"
while IFS='	' read -r b z y x _; do z=${z%.*} y=${y%.*} x=${x%.*}
  /root/ph/out/infer $2 /root/p4/ct/2 ev/$1 --um 9.6 ${3:+--net24 $3 --out 2.4 --fine /root/p4h24/0} $EV --workers 6 --box $((z-8)),$((y-8)),$((x-8)),340,340,340 >> ev/$1.log 2>&1 < /dev/null || { tail -2 ev/$1.log; exit 1; }
done < /root/ph/data/p4h-boxes.tsv
python3 "$H/p4f.py" $([ -n "$ONLY" ] && echo "$1=ev/$1" || for d in ev/*/; do d=${d%/}; echo "${d#ev/}=$d"; done)
