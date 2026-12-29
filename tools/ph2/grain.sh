#!/bin/bash
# grain.sh: the grain reading (docs/ink3d.md): the 2.4 um net and the 9.6 um net on the same places as fine windows (read before: why/), as those brought to 9.36 um (a, b) and as the real coarse scan (r). In /root/ph2/run
cd /root/ph2/run; . /root/env.sh; B=/root/max/out/first24; X="--degrade /root/degrade9.bin --net24 8,48,128,256,320,320/0,1,2,2,4,3/0,0,1,1,1,0/8,384,1 --out 2.4 --dense 4.8 --p 1024 --rim 32"; F=m-9000 C=now
one() { [ -s gr/$1-$F.bin ] || { $B score gr/$1.lst gr/$1.d --from keep/$F.nwc $X > gr/$1.log 2>&1 && mv gr/$1.d/val-0.bin gr/$1-$F.bin || echo "GRAINFAILED $1 $(tail -1 gr/$1.log)"; }; }
export NWC_STORE_BF16=40 NWC_VRAM=15000M; one a & sleep 4; one b & wait; one r & sleep 4
export NWC_STORE_BF16=0.1 NWC_VRAM=12000M; for l in a b r; do [ -s gr/$l-$C.bin ] && continue; python3 whyr.py at gr/$l.lst gr/at-$l; while IFS='	' read -r ct um s; do mkdir -p gr/w-$l/$s; /root/max/out/infer keep/$C.nwc $ct gr/none --um $um --p 256 --raw gr/w-$l/$s --at gr/at-$l/$s.at --holes 1 --workers 8 2>&1 < /dev/null | tail -1 | cut -c1-160; done < gr/at-$l/scans.tsv
  python3 whyr.py rec gr/$l.lst gr/w-$l gr/$l-$C.bin && rm -r /root/ph2/run/gr/w-$l; done; wait; echo GRAINREAD
