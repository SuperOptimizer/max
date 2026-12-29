#!/bin/bash
# src6.sh: the bridge's pool (p6/all6.tsv) and what it has seen (p6/past): the long run's pieces with PHerc1667's 27 volumes in place of the first 14, PHerc0139's lower boxes when they are cut (w0139c), then thinned to a small disk (mkpool6.py)
set -e; cd /root/arm; Q=p6; mkdir -p $Q/past; A="s#/root/arm/w1667/s/#/root/arm/w1667n/s/#"
for f in /root/ph2/long/big-*.lst long2/part-0[0-7].lst; do o=$Q/past/$(basename $(dirname $f))-$(basename $f); [ -s $o ] || sed "$A" $f > $o; done
grep -v "/root/arm/w1667/s/" long2/all.tsv > $Q/src.tsv; for w in w1667n w0139c w0814c; do [ -s $w/pieces.tsv ] && sed 's/\tPHerc\([0-9]*\)-z/\tPHerc\1c-z/' $w/pieces.tsv >> $Q/src.tsv; done   # (names with a c: papyri of their own among the shares)
python3 - $Q/src.tsv <<'P'   # (crops that lie wholly beside a flat slip of their unwrap, 2 mm to each side: their labels are cut out, cutbox.py)
import sys,json,numpy as np
F={s:np.array(json.load(open("/root/arm/p6/flat/flat-"+n+".json")),float) for s,n in (("20261223203033","0358vct"),("20261223155235","1447"),("20261223201402","0211"),("20261223201937","0814"),("20261223220525","0139"))}; L=open(sys.argv[1]).read().splitlines(); O=[]; n=0
for l in L:
    t=l.split("\t"); w=t[4].split(); b=F.get(w[4].split("scans/")[-1][:14]) if t[0]!="hand" else None
    if b is not None: a=np.array(w[:3],float); n0=n; n+=bool(((b[:,:3]<=a)&(b[:,3:]>=a+int(w[3]))).all(1).any())
    if b is None or n==n0: O.append(l)
open(sys.argv[1],"w").writelines(x+"\n" for x in O); print(n,"crops wholly beside flat slips, out")
P
[ -s judge-thirds.tsv ] && python3 zbar.py judge-thirds.tsv $Q/src.tsv
python3 mkpool6.py $Q/src.tsv pool6-gb.tsv $Q/all6.tsv $Q/past/*.lst; cut -f5 $Q/all6.tsv | sort > $Q/in; cat long2/rows.lst 2>/dev/null | sort -u | comm -12 - $Q/in > $Q/rows.lst; rm $Q/in; wc -l < $Q/rows.lst; echo SRC6DONE
