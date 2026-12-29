#!/bin/bash
# hand.sh NAME=CKPT[=NET] ..: what nets say on hand labels of two papyri that none of the arms was taught (PHerc0306B, 0343; 223 windows, tools/ens/sc.sh's setting) -> $OUT/NAME.bin; hand.sh get: the scans' chunks
cd /root/arm/hand; . /root/env.sh; export PYTHONDONTWRITEBYTECODE=1; M=/root/maxb
if [ "$1" = get ]; then [ -f ok ] && exit 0; [ -d val.lst.missing ] || python3 $M/tools/ph2/havit.py val.lst | tail -4 | cut -c1-200; for i in 1 2 3 4 5; do python3 $M/tools/ph2/fetch.py val.lst.missing/list.tsv ${2:-16} | tail -n 1; python3 $M/tools/ph2/havit.py val.lst > havit.txt 2>&1 && { touch ok; tail -n 1 havit.txt; exit 0; }; sleep 5; done; tail -n 2 havit.txt; exit 1; fi
bash /root/arm/hand/hand.sh get 40 || exit 1
for a in "$@"; do IFS== read n c NET <<< "$a"; [ -f $c ] || { echo "HANDFAILED no $c"; exit 1; }; rm -rf $n.d
  NWC_STORE_BF16=40 NWC_VRAM=${RVRAM:-15000M} $M/out/first24 score val.lst $n.d --from $c --degrade /root/degrade9.bin --net24 ${NET:-8,48,128,256,320,320/0,1,2,2,4,3/0,0,1,1,1,0/8,384,1} --out 2.4 --dense 4.8 --p 1024 --rim 32 --hide 1 > $n.log 2>&1 && mv $n.d/val-0.bin $OUT/$n.bin || { echo "HANDFAILED $n $(tail -n 1 $n.log | cut -c1-300)"; exit 1; }; grep "ink above" $n.log | cut -c1-110 | sed "s/^/$n /"; done
