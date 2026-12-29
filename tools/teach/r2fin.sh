#!/bin/bash
# r2fin.sh G N UM SCAN KNOWN.zarr (its -c8 is read) SIDE HELDPIECE "TEXT" [MODE place|strict] : orders, dense places out, volume, tar, edge depth. Run after r2test.sh G and only on a scroll that passed (place), or with strict: only pieces that pass the strict rule themselves
cd /root/sh; . /root/env.sh; export PYTHONPATH=/root/lp OMP_NUM_THREADS=1 JOBS=24; G=$1 N=$2 UM=$3 SCAN=$4 KN=$5 SD=$6 HP=$7 TX=$8 MO=${9:-place}; CT=ctraw/$SCAN; mkdir -p soft edges
python3 - $G $N $SD $MO <<Q
import sys; G,N,SD,MO=sys.argv[1:]; OT={"rev":"fwd","fwd":"rev"}[SD]
T=chr(9); rd=lambda f:[l.split(T) for l in open(f).read().split(chr(10))[1:] if l]
s={r[0]:r for r in rd(f"out/{G}n-side.tsv")}; hs=open(f"out/{G}n-side.tsv").readline().rstrip().split(T); l={r[0]:r for r in rd(f"out/{G}n-lines.tsv")}; o=["sheet"+T+"order"+T+"how"+T+"depth"+T+"cm2"+T+"rows_fwd"+T+"rows_rev"]; out=[]; new={r[0] for r in rd(f"sheets/{G}n/sheets.tsv")}
for r in rd(f"sheets/{G}/sheets.tsv"):
    k=r[0]; a=s.get(k); b=l.get(k); sh=lambda q: float(a[hs.index("share_"+q)])+.005
    try: amt=bool(a) and sh(OT)/sh(SD)>=2**.58
    except ValueError: amt=False
    ok=bool(a) and a[hs.index("side")]==SD; bad=bool(b and b[7]==OT) or amt or (MO=="strict" and not ok)
    if bad: out.append(k)
    o.append(T.join([k,"unknown" if bad else SD,"known" if k not in new else "rows" if ok else "place","0",r[4],*(b[4:6] if b else ("nan","nan"))]))
open(f"out/{N}-orders.tsv","w").write(chr(10).join(o)+chr(10)); print("left out:",out)
Q
cut -f2,3 out/$N-orders.tsv | sort | uniq -c
python3 -W ignore tools/teach/undense.py sheets/$G maps3/$G out/$N-orders.tsv maps3/${G}d
python3 -W ignore tools/soft3d.py sheets/$G $CT $UM maps3/${G}d soft/$G-raw.zarr --order out/$N-orders.tsv --jobs 18 | tail -1
python3 tools/airink.py soft/$G-raw.zarr $CT soft/$G.zarr; python3 lab/setcount.py soft/$G.zarr $UM
python3 tools/clipnear.py soft/$G.zarr soft/$N-m.zarr -.05 $UM $KN
python3 tools/teach/holdbox.py sheets/$G out/$N-orders.tsv soft/$N-holdout.tsv 8 $HP,.5,.5 random:20261227
python3 tools/softmap.py soft/$N-m.zarr soft/$N-s.zarr | tee soft/$N-softmap.txt
python3 tools/fragsend.py $N ${SCAN%/*} $UM soft/$N-s.zarr soft/$G-raw.tsv out/$N-orders.tsv soft/$N-holdout.tsv send-$N "$TX"
sed "s/\tknown\t/\trows\t/" out/$N-orders.tsv > out/$N-om.tsv; python3 tools/teach/marks.py soft/$G-raw.parts out/$N-om.tsv send-$N/marks-$N.tsv
cp soft/$N-softmap.txt send-$N/softmap-$N.txt; python3 -W ignore tools/teach/edge.py sheets/$G $CT $UM out/$N-orders.tsv send-$N/$N-c8.zarr send-$N/$N-edge-c8.zarr --jobs 24 | tail -1
tar cf $N.tar -C send-$N .; ls -l $N.tar; md5sum $N.tar; echo BUILT
