#!/bin/bash
# test7.sh BOXES.tsv START.nwc OUT [STEPS 200]: the loss of whole dense volumes (first24 --solid) on a few boxes before it is trusted with a long run: does the net's level run away, and does blank papyrus push false ink down?
# BOXES.tsv, a line a box: the label volume (its path holds /dense/), the scan's array of the same grid, um, the first voxel z y x of the scan's chunks that are here, and how many a side. MAX: this repo with out/first24 built (/root/max7)
# Trains START for STEPS cubes of 1024^3, the boxes in turn, twice: with the new loss, and with today's; then start and both are scored on the boxes, and on a part of the unseen pair's list (VAL). Prints for ink, blank papyrus and air: mean answer and share over .5
set -o pipefail; B=$1 S=$2 O=$3 N=${4:-200}; M=${MAX:-/root/max7}; [ -f /root/env.sh ] && . /root/env.sh; mkdir -p $O; export PYTHONDONTWRITEBYTECODE=1; NET=8,48,128,256,320,320/0,1,2,2,4,3/0,0,1,1,1,0/8,384,1; V=${VRAM:-30000M}
python3 - $B $O $M <<'P' || exit 1
import sys,os,subprocess,itertools,numpy as np
B,O,M=sys.argv[1:4]; L=[l.split() for l in open(B) if l.strip() and l[0]!="#"]; W=[]; n=np.zeros(3); one=[]
for i,(v,ct,um,z,y,x,d) in enumerate(L):
    um=float(um); s=int(np.ceil(1024*2.4/um+23))//16*16; side=s+64; r=(int(d)-side)//2*2; o=[int(z),int(y),int(x)]; assert r>=0,"the scan's piece is too small"
    f=f"{O}/box{i}.npz"; subprocess.run([sys.executable,M+"/tools/ens/passes.py","count",v,f],check=True); c=np.load(f)["n"].astype("i8").sum((0,2,3,4))*(um/9.6)**3; n+=c; print("box",i,"cells of 9.6 um: papyrus %d, ink over half %d, air %d"%tuple(c))
    P=[tuple((a+(r//4*2 if len(L)==0 else 0)+(r if k else 0))//2*2 for a,k in zip(o,q)) for q in itertools.product((0,1),repeat=3)]; t=f"{side} {ct} - {um:g} {v} 1 0 0 0 0 1 0 0 0 0 1 0"
    W.append(["%d %d %d "%p+t for p in P]); one.append("%d %d %d "%tuple((a+r//2)//2*2 for a in o)+t)
open(O+"/train.lst","w").writelines(w[k]+"\n" for k in range(8) for w in W); open(O+"/box.lst","w").write("\n".join(one)+"\n"); n/=len(L); open(O+"/solid","w").write("%d,%d,4"%(n[0],max(n[1],1000)))
P
echo "--solid $(cat $O/solid)"; python3 $M/tools/ph2/near.py $O/train.lst /root/ph2/run/mix.boxes || exit 1
[ -n "$VAL" ] && awk 'NR%6==1' $VAL > $O/val.lst
t() { local n=$1; shift; rm -rf $O/$n; mkdir -p $O/$n; (cd /root/ph2/run && env -u NWC_SEARCH -u NWC_TUNE NWC_STORE_BF16=40 NWC_VRAM=$V timeout 1500 $M/out/first24 train $O/train.lst $O/$n --hold /root/ph2/run/mix.boxes --async 1 --degrade /root/degrade9.bin --net24 $NET --out 2.4 --dense 4.8 --p 1024 --from $S --heads .2 --lr 3e-4 --hide 0 --cut 0 --curve 0 --stretch 0 --grey 0 --axis /root/arm/axis.tsv --workers ${W:-10} --steps 10000000 --flat 10000000 --stop $N --save $N --warmup 50 --ramp 9 --ema .98 --seed 43 "$@") > $O/$n.log 2>&1 || { echo "TEST7FAILED $n: $(grep -v '^step' $O/$n.log | tail -n 3 | tr '\n' ' ' | cut -c1-400)"; return 1; }
  awk -F'\t' -v N=$N -v n=$n '{i=int(($1-1)*8/N);s[i]+=$2;m[i]++;t+=$3}END{printf "%s: loss by eighths",n;for(j=0;j<8;j++)printf " %.3f",s[j]/m[j];printf "; %.0f ms a step\n",t/NR}' $O/$n/train.tsv; }
s() { local n=$1 c=$2 l; for l in box val; do [ -s $O/$l.lst ] || continue; (cd /root/ph2/run && NWC_STORE_BF16=40 NWC_VRAM=$V $M/out/first24 score $O/$l.lst $O/$n-$l --from $c --degrade /root/degrade9.bin --net24 $NET --out 2.4 --dense 4.8 --p 1024 --rim 32 --stretch 0 --level .276,.760) > $O/$n-$l.log 2>&1 || { echo "TEST7FAILED score $n $l: $(tail -n 2 $O/$n-$l.log | tr '\n' ' ' | cut -c1-300)"; return 1; }; done
  python3 - $O $n <<'P'
import sys,os,numpy as np
O,n=sys.argv[1:]; x=(np.arange(256)+.0)/255
for l in ("box","val"):
    f=f"{O}/{n}-{l}/val-0.bin"
    if not os.path.exists(f): continue
    a=np.fromfile(f,"<i4").reshape(-1,772); G=[(f"box {i}",r[None]) for i,r in enumerate(a)] if l=="box" else [("unseen list, %d places"%len(a),a)]
    for w,r in G: h=r[:,4:].reshape(-1,3,256).sum(0).astype(float); print(f"{n:6s} {w}: "+"; ".join(f"{k} mean {(q@x)/max(q.sum(),1):.3f}, over .5 {100*q[128:].sum()/max(q.sum(),1):.1f} %" for k,q in zip(("ink","blank papyrus","air or off the face"),h)),flush=True)
P
}
s start $S && t new --solid $(cat $O/solid) --level .276,.760 --place .5 && s new $O/new/last.nwc && t old --place 1 --level .276,.760 && s old $O/old/last.nwc; echo TEST7DONE
