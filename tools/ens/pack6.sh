#!/bin/bash
# pack6.sh OUT.tar: all that a fresh machine needs to go on with the long run and its looks beside the kit (kit.tar.gz, 27 December), the label tars and the state: programs' sources, scripts, lists (those drawn ahead too, long2/pre), judges' points and pictures, compiled kernels. No maps, no nets, no scans, no .git. run6.sh (tools/ens) lies in it and does the rest. MANIFEST: the files of every label volume in use with their sizes, so that a label cut out since a tar was made does not come back
set -e; cd /root; L=/root/up6; mkdir -p $L; K=/root/spot/keep/kit/kit.tar.gz; f() { find "$@" -type f -not -path '*/.git/*' -not -name '*.nwc' -size -70M; }
python3 - > /root/arm/save/MANIFEST <<'P'
import os,glob
V=set()
for f in ["/root/arm/p6/all6.tsv","/root/ph2/run/val.lst"]+glob.glob("/root/arm/long2/pre/part-*.lst"):
    for l in open(f):
        t=l.split("\t")[-1].split()
        V|={os.path.realpath(x) for x in t[4:8] if x.startswith(("/root/lab","/root/arm"))}
V|={os.path.realpath(p) for f in glob.glob("/root/arm/twin/*.places") for l in open(f) for p in l.split() if p.startswith("/root/lab")}
for v in sorted(V):
    for a,_,N in os.walk(v):
        for x in N: p=a+"/"+x; print(p,os.path.getsize(p),sep="\t")
P
python3 - <<'P'
import sys,os,glob,collections,numpy as np   # the scan chunks that the looks read, as a list for fetch.py
sys.path.insert(0,"/root/maxn/tools"); from reserved import table; T=table("/root/arm/reserved.tsv"); N=collections.defaultdict(set); A="/root/arm/"; O=A+"save/judge/"; os.makedirs(O,exist_ok=True)
def maps(scan,f,m=34):
    for k in np.loadtxt(f,int,ndmin=2):
        a=np.maximum(k*192-m,0)//128; b=(k*192+191+m)//128
        for d in np.ndindex(*(b-a+1)): N[os.path.basename(scan)].add(tuple((a+np.array(d)).tolist()))
S14={os.path.basename(p)[:14]:p for p in glob.glob("/root/scans/*.zarr")}
for p in ("PHerc0009B","PHerc1447","PHerc0139","PHerc0814"): maps(open(A+f"twin/{p}.scan").read().strip(),A+f"twin/{p}.blocks")
for s in ("20261202112005","20261223155043"): maps(S14[s],A+f"un/pairmap-{s}.lst")
for f,s in (("t1","20261223220525"),("c306","20261202112005"),("c343","20261223155043")): maps(S14[s],A+f"top/{f}.lst")
for f in ("ann/pann.lst","nine.lst"): maps(S14["20261223155235"],A+f)
for l in open("/root/arm/p6/all6.tsv.chunks/list.tsv"):   # (all that the small pool reads)
    v,f=l.rstrip("\n").split("\t"); N[v.split("/")[-1]].update(map(tuple,np.loadtxt(f,int,ndmin=2).tolist()))
for f in ("/root/ph2/run/val.lst",):
    for l in open(f):
        w=l.split("\t")[-1].split(); o=np.array([float(x) for x in w[:3]]).astype(int); d=int(w[3]); a=np.maximum(o-32,0)//128; e=(o+d+31)//128
        if not w[4].startswith("/root/scans/"): continue   # (fragments: their scan lies with the labels)
        n,lv=w[4].split("/")[-2:]; N[n+("" if lv=="0" else "@"+lv)].update((z,y,x) for z in range(a[0],e[0]+1) for y in range(a[1],e[1]+1) for x in range(a[2],e[2]+1))
import json
with open(O+"list.tsv","w") as g:
    for n,K in sorted(N.items(),key=lambda x:-len(x[1])):
        s,_,lv=n.partition("@"); z="/root/scans/"+s+"/"+(lv or "0"); u=n[:14]+("-"+lv if lv else ""); pl=os.path.exists(z+"/.zarray"); top=np.array(json.load(open(z+("/.zarray" if pl else "/zarr.json")))["shape"]); K=[k for k in sorted(K) if (np.array(k)*128<top).all()]
        open(O+u+".chunks","w").writelines("%d %d %d\n"%k for k in K); g.write(("aws:" if pl else "")+f"{T[n[:14]][0]}/volumes/{n}\t{O}{u}.chunks\n")
print(len(N),"scans",sum(map(len,N.values())),"chunks for the pool and the looks")
P
{ echo env.sh; echo degrade9.bin; f nwce nwcf | grep -v "/build/"; f mcc cache-b arm/save/judge; f max maxg maxn | grep -vE "^max[a-z]*/out/"; f maxx maxy | grep -v "/out/"; echo maxx/out/first24
  find arm -maxdepth 1 -type f -size -70M; f arm/un; find arm/ceil arm/ann arm/nine arm/stroke arm/w1667 arm/save arm/twin arm/pairmap -maxdepth 1 -type f -size -70M -not -name '*.nwc' -not -name '*.tar'; f arm/twin | grep -E "/h-[^/]*npz$|[.]txt$"
  find arm/long2 -maxdepth 1 -type f -size -200M -not -name '*.zbar' -not -name 'was-*' -not -name 'all.*' -not -name 'old.tsv' -not -name 'p1447all*' -not -name 'n-0*'; f arm/p6 | grep -v try; f arm/top | grep -v 'pic1\|t1d'; f arm/long2/pre arm/long2/__pycache__; find arm/long2/look arm/long2/br arm/long2/keep -maxdepth 1 -type f -not -name '*.nwc'; echo arm/long2/run/train.tsv; echo arm/long2/run/at
  find r0211 -maxdepth 1 -type f -size -70M; f ph2/run ph2/long ph2/in -newer $K | grep -v "^ph2/run/ev/"; } 2>/dev/null | sed 's#^/root/##' | sort -u > $L/files
cp arm/run6.sh run6.sh; echo run6.sh >> $L/files; sort -u -o $L/files $L/files
tar cf $1 --owner=0 --group=0 --numeric-owner -C /root -T $L/files; ls -la $1 | cut -c24-; wc -l < $L/files; wc -l < arm/save/MANIFEST; sha256sum $1
