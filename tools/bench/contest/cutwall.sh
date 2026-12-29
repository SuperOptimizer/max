# cutwall.sh S W UM: the strip cut at W columns, then a second look for the scan's shell: what lay farther out (other pieces of the shell, hung on bridges) is gone, so shell that it hid lies outermost now
S=$1; W=$2; export UM=$3; cd /root/$S; . /root/env.sh; P="nice python3 -W ignore"; [ -e lay/wall2.txt ] && { echo "done before"; exit 1; }; cp lay/s.air.json lay/s.air1.json
$P /root/pkg/crop.py lay/s $W | head -1; mv lay/s.wall.u8 lay/s.wall1.u8; $P /root/pkg/wall.py lay/s umb0.txt 10 > lay/wall2.txt 2>&1; head -6 lay/wall2.txt | cut -c1-200
$P - <<'P'
import numpy as np, json, os
O="lay/s"; h,w=map(int,open(O+".txt").read().split()[:2]); a=np.fromfile(O+".wall1.u8","u1").reshape(h,w); b=np.memmap(O+".wall.u8","u1","r+",shape=(h,w)); mm2=(8e-3*float(os.environ["UM"]))**2/100; n=round(float(a.sum())*mm2,1); print("first round inside the cut", n, "second", round(float(b.sum())*mm2,1)); b[:]=b|a; b.flush()
A=json.load(open(O+".air1.json")); J=json.load(open(O+".air.json")); f=J["wall"]; c0=A["wall"]["cm2"]; s=n/max(sum(c0),1e-9); f["cm2"]=[round(x*s+y,2) for x,y in zip(c0,f["cm2"])]; json.dump(J,open(O+".air.json","w")); os.remove(O+".wall1.u8"); print(f)
P
python3 /root/stripnums.py $S $W $UM 2>&1 | sed "s/held layer of trusted.*//"
python3 - <<P
L=[l.rstrip("\n").split("\t") for l in open("/root/$S/lay/levelsteps.tsv")][1:]
T=[(abs(float(l[0])),int(l[4])*8e-5*$UM/10,int(l[6])) for l in L if int(l[4])<$W]
print("steps over 3 mm:",len(T),"over 5:",sum(s[0]>5 for s in T),"over 10:",sum(s[0]>10 for s in T),"by m:",[sum(k<=s[1]<k+1 for s in T) for k in range(14)],"z:",[sum(k*2000<=s[2]<k*2000+2000 for s in T) for k in range(10)])
P
