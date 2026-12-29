#!/bin/bash
# tim.sh MAXDIR NAME [ENV=..]: 40 steps of phase 2's own call at 1024^3; ms by kind of window (labels / map), the first ten left out; loss of each step kept
cd /root/ph2/run; . /root/env.sh; export NWC_STORE_BF16=40; d=$1 n=$2; shift 2; [ $# -gt 0 ] && export "$@"; mkdir -p tim; [ -d tim/$n ] && rm -r tim/$n
$d/out/first24 train ${L:-mix.lst} tim/$n --hold ${HOLD:-mix.boxes} --degrade /root/degrade9.bin --net24 ${NET:-8,48,128,256,320,320/0,1,2,2,4,3/0,0,1,1,1,0/8,384} --out 2.4 --dense 4.8 --p 1024 --from ${FROM:-keep/p1-9000.nwc} --heads .2 --lr 1e-3 --hide ${HIDE:-.4} --curve .08 --workers ${WK:-8} --steps ${S:-40} --flat 1000 --warmup 300 --seed 43 --save 100000 > tim/$n.log 2>&1 || tail -3 tim/$n.log
grep -a "^step" tim/$n.log | tail -1 | cut -c1-230; python3 - tim/$n/train.tsv <<'P'
import sys,numpy as np
r=[l.split("\t") for l in open(sys.argv[1]) if l[0].isdigit()]; s=np.array([float(x[0]) for x in r]); m=np.array([float(x[2]) for x in r]); L=np.array([float(x[1]) for x in r]); k=s>10; q=m[k]; print("%d steps, ms: median %.0f, mean %.0f, quarter %.0f, three quarters %.0f; mean loss %.5f"%(k.sum(),np.median(q),q.mean(),*np.quantile(q,(.25,.75)),L.mean()))
P
