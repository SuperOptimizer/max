#!/bin/bash
# rawq.sh prep | read: what q 8 costs the net: the same places of PHerc1667's 2.4 um scan (hand labels, not w029) read from the q 8 copy and from the bucket's plain volume, by step 9,000's net
cd /root/ph2/run; . /root/env.sh; export NWC_STORE_BF16=40 NWC_VRAM=30000M; M=/root/maxd; N=20251217075048-2.399um-0.2m-78keV-masked.zarr
D="--degrade /root/degrade9.bin --net24 8,48,128,256,320,320/0,1,2,2,4,3/0,0,1,1,1,0/8,384,1 --out 2.4 --dense 4.8 --p 1024 --rim 32"; mkdir -p rawq
if [ "$1" = prep ]; then
  [ -s rawq/q8.lst ] || python3 - <<P
import random,sys; sys.path.insert(0,"$M/tools/ens")
from known import known
L=[l for l in open("mix.lst") if "/$N/0 " in l and "all-pherc1667" in l]; random.Random(1667).shuffle(L); P=[]
for l in L:
    o=[int(v) for v in l.split()[:3]]
    if any(all(abs(a-b)<1168 for a,b in zip(o,p)) for p in P) or known(l)<20000: continue
    P.append(o); open("rawq/q8.lst","a").write(l)
    if len(P)==24: break
print(len(P),"windows of",len(L))
P
  sed "s#/root/scans/$N/0#/root/raw/$N/0#" rawq/q8.lst > rawq/raw.lst; mkdir -p /root/raw
  python3 $M/tools/ph2/near.py rawq/q8.lst mix.boxes; SCANS=/root/scans python3 $M/tools/ph2/havit.py rawq/q8.lst | tail -1
  python3 - <<P
import numpy as np
S=set()
for l in open("rawq/q8.lst"):
    w=l.split(); o=np.array(w[:3],int); d=int(w[3]); a=np.maximum(o-32,0)//128; e=(o+d+31)//128
    S|={(z,y,x) for z in range(a[0],e[0]+1) for y in range(a[1],e[1]+1) for x in range(a[2],e[2]+1)}
open("rawq/raw.chunks","w").write("".join("%d %d %d\n"%k for k in sorted(S))); print(len(S),"chunks, %.0f GB"%(len(S)*128**3/1e9))
P
  printf 'aws:PHerc1667/volumes/%s\t/root/ph2/run/rawq/raw.chunks\n' $N > rawq/raw.tsv; VOLGET=/root/raw nice python3 $M/tools/ph2/fetch.py rawq/raw.tsv 48 && echo RAWDATA; exit; fi
for k in q8 raw; do [ -s rawq/$k.bin ] || { rm -rf rawq/$k.d; $M/out/first24 score rawq/$k.lst rawq/$k.d --from keep/s-9000.nwc $D --hide 1 > rawq/$k.log 2>&1 && mv rawq/$k.d/val-0.bin rawq/$k.bin; } || echo "RAWQFAILED $k $(tail -n 1 rawq/$k.log)"; done
python3 $M/tools/ph1/unseen.py --of 1667 rawq/q8.bin rawq/raw.bin | tail -6; echo RAWQDONE
