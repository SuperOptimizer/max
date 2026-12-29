# p3size.py BOXES.csv EVERY: how many GB the scan's chunks of Paris 3's drawn boxes are, at level 0 and 2, from the shards' indexes alone (a sample of the boxes)
import csv,sys,os,numpy as np; sys.path[:0]=["/root/maxd/tools"]; os.environ["VOLGET"]="/root/tq/p3idx"; import volget as V
from concurrent.futures import ThreadPoolExecutor
S="PHercParis3/volumes/20260427095331-2.400um-0.2m-78keV-masked.zarr"; R=[r for r in csv.DictReader(open(sys.argv[1])) if r["labels"]=="1"]; Q=R[::int(sys.argv[2])]
for lv in (2,0):
    v=V.Vol(S,lv); side=1536*4//2**lv//v.c; q=float(__import__("re").search(r'"q": *([0-9.]+)',open(v.d+"/zarr.json").read())[1]); tot=[]
    print("level",lv,"shape",v.shape,"chunk",v.c,"shard",v.N,"q",q,flush=True)
    for r in Q:
        o=np.array([int(r[k]) for k in "zyx"])*4//2**lv//v.c; K=sorted({tuple(((o+c)//v.N).tolist()) for c in np.ndindex(side,side,side)}) if side<=12 else sorted({(a,b,c) for a in range(o[0]//v.N,(o[0]+side-1)//v.N+1) for b in range(o[1]//v.N,(o[1]+side-1)//v.N+1) for c in range(o[2]//v.N,(o[2]+side-1)//v.N+1)})
        with ThreadPoolExecutor(40) as e: I=dict(zip(K,e.map(v.idx,K)))
        n=b=0
        for k,i in I.items():
            if i is None: continue
            a=np.array(i).reshape(v.N,v.N,v.N,2) if not isinstance(i,np.ndarray) or i.ndim!=4 else i
            lo=[max(int(o[d])-k[d]*v.N,0) for d in range(3)]; hi=[min(int(o[d])+side-k[d]*v.N,v.N) for d in range(3)]; s=a[lo[0]:hi[0],lo[1]:hi[1],lo[2]:hi[2]]; m=s[...,0]!=2**64-1; n+=int(m.sum()); b+=int(s[...,1][m].sum())
        tot.append((n,b,float(r["cm2"]))); print(r["box"],"%d of %d chunks, %.2f GB, %s cm2"%(n,side**3,b/1e9,r["cm2"]),flush=True)
    t=np.array(tot,float); print("LEVEL",lv,"q",q,"mean a box %.2f GB, %.0f chunks, %.1f KB a chunk; 110 boxes %.0f GB"%(t[:,1].mean()/1e9,t[:,0].mean(),t[:,1].sum()/t[:,0].sum()/1e3,t[:,1].mean()*110/1e9),flush=True)
print("P3SIZEDONE %.2f GB asked"%(V.GOT[0]/1e9))
