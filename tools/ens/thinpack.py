"""thinpack.py ROOT: after thinpool.py, on a copy of the machine's /root without scans and labels: ROOT/arm/save/judge (the chunks that pool and looks read; only what the old lists named, so no scan is needed) and ROOT/arm/save/MANIFEST (only the label volumes still in use) are written anew"""
import sys,os,re,glob,collections,numpy as np
R=sys.argv[1].rstrip("/")+"/"; A=R+"arm/"; H=os.path.dirname(os.path.abspath(__file__)); sys.path[:0]=[H,H+"/.."]; from partchunks import need,K
O=A+"save/judge/"; Q=A+"p6/all6.tsv.chunks/"; N=collections.defaultdict(set)
def ld(f): a=np.loadtxt(f,np.int64,ndmin=2); return set(((a[:,0]*K+a[:,1])*K+a[:,2]).tolist())
def maps(s,f,m=34):
    for k in np.loadtxt(f,int,ndmin=2):
        a=np.maximum(k*192-m,0)//128; b=(k*192+191+m)//128; N[s].update(int((z*K+y)*K+x) for z in range(a[0],b[0]+1) for y in range(a[1],b[1]+1) for x in range(a[2],b[2]+1))
for p in ("PHerc0009B","PHerc1447","PHerc0139","PHerc0814"): maps(os.path.basename(open(A+f"twin/{p}.scan").read().strip())[:14],A+f"twin/{p}.blocks")
for s in ("20261202112005","20261223155043"): maps(s,A+f"un/pairmap-{s}.lst")
for f,s in (("t1","20261223220525"),("c306","20261202112005"),("c343","20261223155043"),("s1447","20261223155235")): os.path.exists(A+f"top/{f}.lst") and maps(s,A+f"top/{f}.lst")
for f in ("ann/pann.lst","nine.lst"): maps("20261223155235",A+f)
for f in glob.glob(Q+"*.chunks"): N[os.path.basename(f)[:-7]]|=ld(f)
old={os.path.basename(l.rstrip("\n").split("\t")[1])[:-7]:l for l in open(O+"list.tsv")}; extra=ld(A+"top/s1447.chunks") if os.path.exists(A+"top/s1447.chunks") else set(); out=[]; tot=lack=0
for u in old: s=ld(O+u+".chunks"); w=A+"p6/all6.tsv.chunks.was/"+u+".chunks"; N[u]|=s-ld(w) if os.path.exists(w) else s   # (what the looks and the held-out list read beside the pool stays)
N={u:s for u,s in N.items() if s}
for u,s in sorted(N.items(),key=lambda x:-len(x[1])):
    if u not in old: print("not in the old list:",u,len(s)); continue
    h=ld(O+u+".chunks")|(extra if u=="20261223155235" else set()); lack+=len(s-h); s=sorted(s&h); open(O+u+".chunks","w",newline="\n").writelines("%d %d %d\n"%(k//K//K,k//K%K,k%K) for k in s); out.append(old[u]); tot+=len(s)
for f in glob.glob(O+"*.chunks"): os.path.basename(f)[:-7] in N or os.remove(f)
open(O+"list.tsv","w",newline="\n").writelines(out); print(len(out),"scans,",tot,"chunks for the pool and the looks;",lack,"wanted that the old lists do not have (beyond the scan's edge);",len(old)-len(out),"scans left out")
V={x for l in open(A+"p6/all6.tsv") for x in l.rstrip("\n").split("\t")[4].split()[4:8] if x.startswith(("/root/lab","/root/arm"))}|{p for f in glob.glob(A+"twin/*.places") for l in open(f) for p in l.split() if p.startswith("/root/lab")}
W=re.compile(r"/lab/set/(all-pherc0306b-v3|pherc0172-nader-chen|pherc0343-chen|pherc0343p-ir)\.zarr"); vol=lambda p: (re.match(r".*?\.zarr",p) or [os.path.dirname(p)])[0]; M=open(A+"save/MANIFEST").read().splitlines(True); keep=[l for l in M if W.search(l) or vol(l.split("\t")[0]) in V]
open(A+"save/MANIFEST","w",newline="\n").writelines(keep); have={vol(l.split("\t")[0]) for l in keep}; print(len(keep),"of",len(M),"label files in use,",round(sum(int(l.split("\t")[1]) for l in keep)/1e9,1),"GB in",len(have),"volumes; not in the manifest:",sorted(V-have)[:5])
