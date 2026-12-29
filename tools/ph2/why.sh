#!/bin/bash
# why.sh NET..: does a net fit what it was trained on? The windows of why.py (why-seen.lst, why-new.lst) and the unseen scrolls' (val.lst), read by a 9.6 um net (infer --at) beside the 2.4 um net's records (first24 score on the same lists: why/m-9000-all.bin); tables by whyr.py. In /root/ph2/run
cd /root/ph2/run; . /root/env.sh
python3 - <<'P'
import numpy as np; D=np.dtype([("item","<i4"),("at","<i4",3),("h","<i4",(3,256))]); K={tuple(a) for a in np.fromfile("why/m-9000-all.bin",D)["at"].tolist()}
for t in ("seen","new"): o=[l for l in open(f"why-{t}.lst") if tuple(int(v)+32 for v in l.split()[:3]) in K]; open(f"why-{t}x.lst","w").writelines(o); print(t,len(o))
P
export NWC_STORE_BF16=0.1; for n in $*; do until [ -s keep/$n.nwc ]; do sleep 3; done; for l in seenx newx val; do L=why-$l.lst; [ $l = val ] && L=val.lst; python3 whyr.py at $L why/at-$l; [ -s why/$n-$l.bin ] && continue; mkdir -p why/$n-$l
  while IFS='	' read -r ct um s; do mkdir -p why/$n-$l/$s; [ "$(cat why/$n-$l/$s/windows.tsv 2>/dev/null | wc -l)" = "$(wc -l < why/at-$l/$s.at)" ] && continue; /root/max/out/infer keep/$n.nwc $ct why/none --um $um --p 256 --raw why/$n-$l/$s --at why/at-$l/$s.at --holes 1 --workers 12 2>&1 < /dev/null | grep "^infer: [0-9]\|^infer: [^f]" | tail -1 | cut -c1-200; done < why/at-$l/scans.tsv
  python3 whyr.py rec $L why/$n-$l why/$n-$l.bin && rm -r /root/ph2/run/why/$n-$l; done
python3 whyr.py table why-seenx.lst why/m-9000-all.bin why/$n-seenx.bin; python3 whyr.py table why-newx.lst why/m-9000-all.bin why/$n-newx.bin
python3 /root/max/tools/ph1/unseen.py --of 0306B,0343 unseen/m-9000.bin why/$n-val.bin | tail -4; echo COARSE $n; done
