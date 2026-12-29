#!/bin/bash
# extra.sh NET..: the readings that decide nothing: hand labels on 0172 and 0139 (hand.lst: 7.9, 9.4 and 2.4 um), and the fine windows no list came near (gr/fine.lst), each net less the first. In /root/ph2/run
cd /root/ph2/run; . /root/env.sh; export NWC_STORE_BF16=40 NWC_VRAM=30000M; M=/root/max; mkdir -p hand
D="--degrade /root/degrade9.bin --net24 8,48,128,256,320,320/0,1,2,2,4,3/0,0,1,1,1,0/8,384,1 --out 2.4 --dense 4.8 --p 1024 --rim 32"
one() { [ -s $3-$2.bin ] || { $M/out/first24 score $1 $3-$2.d --from keep/$2.nwc $D > $3-$2.log 2>&1 && mv $3-$2.d/val-0.bin $3-$2.bin; } || echo "EXTRAFAILED $1 $2"; }
for n in "$@"; do one hand.lst $n hand/h; one gr/fine.lst $n gr/fine; done
echo "hand labels"; python3 $M/tools/ph1/unseen.py --of 0172,0139-9.4um,0139-2.4um $(for n in "$@"; do echo hand/h-$n.bin; done); echo "fine windows no list came near"; python3 whyr.py table gr/fine.lst $(for n in "$@"; do echo gr/fine-$n.bin; done); echo EXTRADONE
