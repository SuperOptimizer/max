# senseexact.sh SCROLL LO HI [PAR 3] [THREADS 8]: every slab solved with both senses of winding to the least cost there is (uw solve --all 1; the least cost does not hang on the start), in Jx (as read) and Jy (the other sense); sense4.py's lines and the slabs together, as senseall.sh. For a scroll where senseall.sh's quick solves got stuck: two senses differ only in the links over the cut, so two least costs lie at most twice their weight apart. START/K.n: numbers to begin with, else J's own
S=$1; LO=$2; HI=$3; cd /root/$S; . /root/env.sh; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONWARNINGS=ignore UW_THREADS=${5:-8}; mkdir -p Jx Jy logs
one() { k=$1; [ -s logs/exact-$k.txt ] && return; for e in s geo.npz spc.npy npz rel.npy; do ln -f ./Jw/$k.$e ./Jx/$k.$e; done; nice python3 /root/pkg/flip.py Jw $k Jy > logs/exflip$k.log || return 1
 python3 - $k <<'P' || return 1
import sys,os,numpy as np
k=sys.argv[1]; p=f"START/{k}.n"; c=np.fromfile(p if os.path.exists(p) else f"Jw/{k}.n","i4")
for a,b in (("Jw","Jx"),("Jy","Jy")):
    f=open(f"{a}/{k}.g","rb"); h=f.readline(); n=int(h.split()[1]); assert c.size==n; f.seek(4*n,1); r=f.read(); f.close(); open(f"{b}/{k}.t","wb").write(h+c.tobytes()+r); os.replace(f"{b}/{k}.t",f"{b}/{k}.g")
P
 for J in Jx Jy; do nice bin/uwk solve ./$J/$k.g ./$J/$k.n --all 1 --verb 1 > logs/exact-$J$k.log 2>&1 || return 1; done
 nice python3 /root/pkg/sense4.py $k Jx Jy > logs/exact-$k.part && mv logs/exact-$k.part logs/exact-$k.txt; rm -f ./Jy/$k.* ./Jx/$k.g; }
n=0; for k in $(seq $HI -1 $LO); do one $k & n=$((n + 1)); [ $((n % ${4:-3})) = 0 ] && wait; done; wait
python3 - $LO $HI $(cat w/sense) <<'P' | tee logs/senseexact.txt
import re, sys, statistics as st
lo, hi, s = map(int, sys.argv[1:]); R = []; V = 0
for k in range(lo, hi + 1):
    try: t = open(f"logs/exact-{k}.txt").read()
    except OSError: print(k, "not solved"); continue
    m, e, h = map(float, re.search(r"height .*mean (-?\d+) \+- (\d+), higher in ([\d.]+)", t).groups()); d = int(re.search(r"Jm less Jw: (-?\d+)|Jy less Jx: (-?\d+)", t).group(0).split()[-1]); w = int(re.search(r"weight (\d+) of", open(f"logs/exflip{k}.log").read())[1]); R.append(m); V += e * e
    print(f"slab {k}: the other sense misses {m:+.0f} +- {e:.0f} more a block, higher in {h:.2f}; {d:+d} in all, at most {2 * w} possible{'  STUCK' if abs(d) > 2 * w else ''}")
T = sum(R); print(f"exact, {len(R)} slabs: for {s:+d} by {T / max(V, 1) ** .5:.1f} of the slabs' own errors, {T / len(R) / (st.stdev(R) / len(R) ** .5):.1f} by their scatter; {sum(r < 0 for r in R)} slabs lean against it"); print("EXACT ENDS")
P
