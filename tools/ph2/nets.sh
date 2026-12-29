#!/bin/bash
# nets.sh: is card time better spent on more overlap or on more nets? One window centred on each of the 223 places of 0306B and 0343, by each net; then the mean of the probabilities of two or three of them. When the pair is over; then the card goes to trial 1. In /root/ph2/run
cd /root/ph2/run; . /root/env.sh; until grep -q CHAINDONE pair.log; do sleep 1; done; export NWC_ACT=bf16; mkdir -p av
N24="--net24 8,48,128,256,320,320/0,1,2,2,4,3/0,0,1,1,1,0/8,384,1 --out 2.4"
one() { [ -s av/$1.bin ] && return; while IFS='	' read -r ct um s; do mkdir -p av/$1/$s; $2 keep/$1.nwc $ct av/none --um $um --p 256 $3 --raw av/$1/$s --at why/at-val/$s.at --holes 1 --workers 10 2>&1 < /dev/null | grep "^infer" | tail -1 | cut -c1-120; done < why/at-val/scans.tsv; }
export NWC_STORE_BF16=0.1 NWC_VRAM=12000M; for n in now armC l1-20000 l1-50000; do one $n /root/max/out/infer; done
export NWC_STORE_BF16=40 NWC_VRAM=30000M; for n in m-9000 pr-B; do one $n /root/max/out/infer-nwcc "$N24"; done; echo NETSREAD
echo "t1 mix-t1.lst" > go-t1; python3 netmean.py; echo NETSDONE
