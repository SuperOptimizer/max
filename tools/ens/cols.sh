#!/bin/bash
# cols.sh: PHerc0211's whole strip (97 boxes of the three teachers' labels) made ready for the stroke arms: columns 4 and 8 (drawn by lot among six clear ones, seed 20261227) become the judge, their labels and the dark patches go from every volume; crops, strokes, the scan's chunks the judge needs
cd /root/arm; . /root/env.sh; export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 SCANS=/root/scans VOLGET=/root/scans; say() { echo "$(date -u +%H:%M:%S) $*"; }; T=/root/r0211 N=/root/maxn/tools; S=/root/scans/20261223201402-9.362um-1.2m-113keV-vctomo-pag1000-masked.zarr; C4=52206-53020 C8=55944-56772
mkdir -p cols/lab cols/w cols/s cols/counts
[ -f cols/joined ] || { for i in $(seq 1 200); do JOBS=8 python3 $N/ens/boxjoin.py PHerc0211 /root/lab/n0211 $S 9.362 12877 /root/arm/cols/lab /root/arm/cols/w > cols/join.log 2>&1; [ -f /root/lab/n0211/ALL ] && [ $(ls -d cols/lab/*-x0[0-9]*[0-9].zarr | wc -l) -ge $(ls /root/lab/n0211 | grep -c 'zst$') ] && break; sleep 10; done; tail -n 2 cols/join.log | cut -c1-300; touch cols/joined; }; say "$(ls -d cols/lab/*-x*[0-9].zarr | wc -l) volumes"
[ -s cols/held.npz ] || { SEEN=$T/whole.npz python3 $T/turnjudge.py pts $T/unroll.map cols/lab cols/held0.npz $C4:300-1430 $C8:280-1470; python3 - <<'P'
import numpy as np
z=np.load("cols/held0.npz"); d=np.load("dark0211.npz"); w=int(d["w"]); D=np.unpackbits(d["dark"],axis=1)[:,:w]>0; r=z["rc"]; k=~D[r[:,0].astype(int),r[:,1].astype(int)-int(d["c0"])]; print("outside the dark patches",k.mean().round(3)); np.savez_compressed("cols/held.npz",**{n:z[n][k] for n in z.files}); P=z["P"][k]; n=z["n"][k]; C=np.unique(np.concatenate([np.floor((P+e*n)/192).astype(int) for e in (-5,0,5)]),axis=0); np.savetxt("cols/held.lst",C,"%d"); a=(37.45e-4)**2; print(len(P)*a,"cm2;",len(C),"chunks"); W=set()
for q in C:
    a=np.maximum(q*192-40,0)//128; b=(q*192+192+39)//128; W|={(z,y,x) for z in range(a[0],b[0]+1) for y in range(a[1],b[1]+1) for x in range(a[2],b[2]+1)}
nm="20261223201402-9.362um-1.2m-113keV-vctomo-pag1000-masked.zarr"; A=set(map(tuple,np.loadtxt("/root/scans/"+nm+".done",int,ndmin=2).tolist())); m=sorted(W-A); print(len(W),"chunks of the scan,",len(m),"to fetch"); np.savetxt("cols/s.chunks",np.array(m).reshape(-1,3),"%d"); open("cols/s.tsv","w").write(f"PHerc0211/volumes/{nm}\t/root/arm/cols/s.chunks\n")
P
[ -s cols/s.chunks ] && python3 $N/ph2/fetch.py cols/s.tsv 32 | tail -1; }; say JUDGE
[ -f cols/cut ] || { python3 cutout.py $T/unroll.map cols/lab 5 dark0211.npz $C4 $C8 && touch cols/cut; }; say CUT
ls -d cols/lab/*-x*[0-9].zarr | xargs -P 3 -I{} sh -c 'b=$(basename {}); [ -s cols/s/$b.txt ] || { JOBS=4 python3 /root/maxf/tools/softmap.py {} cols/s/$b .276 .760 > cols/s/$b.txt.t && mv cols/s/$b.txt.t cols/s/$b.txt; } || echo "FAILED stretch $b"'; say STRETCHED
cat cols/w/*.lst | sed "s#/root/lab/s/#/root/arm/cols/s/#; s#/root/arm/cols/lab/#/root/arm/cols/s/#" > cols/win.lst
COUNTS=/root/arm/cols/counts BOXES=/root/ph2/run/mix.boxes JOBS=8 python3 $N/ens/cover.py cols/pieces.tsv cols/win.lst | tail -3; cut -f5 cols/pieces.tsv > cols/pieces.lst; head -1 cols/pieces.lst
JOBS=8 python3 strokes.py cols/pieces.lst cols/pieces.npy; say COLSDONE
