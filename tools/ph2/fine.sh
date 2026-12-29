#!/bin/bash
# fine.sh NET..: nets on the fine windows that no list came near (gr/fine.lst), then the card is given back. In /root/ph2/run
cd /root/ph2/run; . /root/env.sh; export NWC_STORE_BF16=40 NWC_VRAM=30000M; until grep -q CARDFREE edge1.log; do sleep 1; done
for n in "$@"; do [ -s gr/fine-$n.bin ] || { /root/max/out/first24 score gr/fine.lst gr/fine-$n.d --from keep/$n.nwc --degrade /root/degrade9.bin --net24 8,48,128,256,320,320/0,1,2,2,4,3/0,0,1,1,1,0/8,384,1 --out 2.4 --dense 4.8 --p 1024 --rim 32 > gr/fine-$n.log 2>&1 && mv gr/fine-$n.d/val-0.bin gr/fine-$n.bin || echo "FINEFAILED $n"; }; done
rmdir hold; python3 whyr.py table gr/fine.lst $(for n in "$@"; do echo gr/fine-$n.bin; done); echo FINEDONE
