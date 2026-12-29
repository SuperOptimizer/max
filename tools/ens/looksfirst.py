"""looksfirst.py ROOT: the scan chunks of ROOT/arm/save/judge that the looks read, apart from the pool's, as ROOT/arm/save/judge/looks/ (list.tsv for fetch.py): fetched first, a fresh machine can read nets while the pool is still on its way (thinpack.py wrote the whole)"""
import sys,os,glob,numpy as np
R=sys.argv[1].rstrip("/")+"/"; A=R+"arm/"; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); from partchunks import K
O=A+"save/judge/"; L=O+"looks/"; os.makedirs(L,exist_ok=True); ld=lambda f: set((lambda a: (a[:,0]*K+a[:,1])*K+a[:,2])(np.loadtxt(f,np.int64,ndmin=2)).tolist()) if os.path.exists(f) else set(); N={}
def maps(s,f,m=34):
    for k in np.loadtxt(f,int,ndmin=2):
        a=np.maximum(k*192-m,0)//128; b=(k*192+191+m)//128; N.setdefault(s,set()).update(int((z*K+y)*K+x) for z in range(a[0],b[0]+1) for y in range(a[1],b[1]+1) for x in range(a[2],b[2]+1))
for p in ("PHerc0009B","PHerc1447","PHerc0139","PHerc0814"): maps(os.path.basename(open(A+f"twin/{p}.scan").read().strip())[:14],A+f"twin/{p}.blocks")
for s in ("20261202112005","20261223155043"): maps(s,A+f"un/pairmap-{s}.lst")
for f,s in (("t1","20261223220525"),("c306","20261202112005"),("c343","20261223155043"),("s1447","20261223155235")): os.path.exists(A+f"top/{f}.lst") and maps(s,A+f"top/{f}.lst")
for f in ("ann/pann.lst","nine.lst"): maps("20261223155235",A+f)
out=[]; n=0
for l in open(O+"list.tsv"):
    v,p=l.rstrip("\n").split("\t"); u=os.path.basename(p); h=ld(O+u); s=sorted((h-ld(A+"p6/all6.tsv.chunks/"+u))|(N.get(u[:-7],set())&h))
    if s: open(L+u,"w",newline="\n").writelines("%d %d %d\n"%(k//K//K,k//K%K,k%K) for k in s); out.append(f"{v}\t{os.path.dirname(p)}/looks/{u}\n"); n+=len(s); print(u,len(s),"of",len(h))
open(L+"list.tsv","w",newline="\n").writelines(out); print(len(out),"scans,",n,"chunks for the looks alone")
