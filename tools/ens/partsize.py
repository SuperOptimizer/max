"""partsize.py LIST ..: how many scan chunks (128^3) each list reads, what is new against the lists before it and what against all that lies here (fetch.py's SCAN.done), in GB: what a fresh machine must fetch, and how much new ground a part brings. A scan's chunk counts with the mean of what lies here (blocks on the disk by its .done: most scans are shards of 1024^3, sparse files that tell nothing of one chunk; the first version, 28 December, counted those as nothing)"""
import sys,os,glob,subprocess,collections,numpy as np
seen=set(); tot=0; M={}; H={}; K=1<<20
def scan(p):
    if p in M: return
    v,l=os.path.dirname(p),os.path.basename(p); f=v+(".done" if l=="0" else f".{l}.done")
    if not p.startswith("/root/scans") or not os.path.exists(f): M[p]=0; H[p]=set(); return
    a=np.unique(np.loadtxt(f,np.int64,ndmin=2),axis=0); H[p]=set((a@np.array([K*K,K,1])).tolist()); M[p]=int(subprocess.run(["du","-s","-B1",p],capture_output=True,text=True).stdout.split()[0])/max(len(a),1)
for f in sys.argv[1:]:
    need=collections.defaultdict(set)
    for l in open(f):
        w=l.split("\t")[-1].split(); o=np.array([float(x) for x in w[:3]]).astype(int); d=int(w[3]); a=np.maximum(o-32,0)//128; e=(o+d+31)//128; need[w[4]].update((z*K+y)*K+x for z in range(a[0],e[0]+1) for y in range(a[1],e[1]+1) for x in range(a[2],e[2]+1))
    g=h=m=c=n=0; T=collections.Counter()
    for p,k in need.items(): scan(p); new={(p,x) for x in k}-seen; seen|=new; c+=len(k); n+=len(new); g+=len(k)*M[p]; h+=len(new)*M[p]; x=len(k-H[p]) if M[p] else 0; m+=x*M[p]; T[p.split("/")[-2][:14]]+=len(new)*M[p]/1e9
    tot+=h; print(f"{f}: {c} chunks {g/1e9:.1f} GB; new against the lists before {n} chunks {h/1e9:.1f} GB (all so far {tot/1e9:.1f} GB), not on this disk {m/1e9:.1f} GB; most new:",{a:round(b,1) for a,b in T.most_common(5)},flush=True)
