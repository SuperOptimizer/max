"""holdtest.py BOX..: is every label of the held-out turns gone, and most of their neighbours within .6 mm? The turns places come from the public unwrap (strips under R), the volumes as sent under R/BOX.zarr, as blanked under /root/lab/p3 (paths of the machine)"""
import sys,os,glob,subprocess,numpy as np,tifffile
from numcodecs import Zstd
R="/root/ph2/p3/test"; Z=Zstd(); T={"A":(78695,81712),"B":(64489,67453),"C":(135822,138821)}   # (strips are counted from the outer end, the map from the core: column c lies at 284,096 - c)
def lab(f,p):
    v=np.zeros(len(p),np.uint8); c=p//128; k=(c[:,0]<<40)|(c[:,1]<<20)|c[:,2]
    for q in np.unique(k):
        w=k==q; h=f"{f}/{int(q>>40)}.{int((q>>20)&0xfffff)}.{int(q&0xfffff)}"
        if os.path.exists(h): r=p[w]%128; v[w]=np.frombuffer(Z.decode(open(h,"rb").read()),np.uint8).reshape(128,128,128)[r[:,0],r[:,1],r[:,2]]
    return v
P={}
for t,(a,b) in T.items():
    K=[]
    for s in range(a//6675,b//6675+1):
        d=glob.glob(f"{R}/**/strip-{s:03d}",recursive=True)[0]; q=np.stack([tifffile.imread(f"{d}/{k}.tif")[::3] for k in "zyx"],-1); i0,i1=max(a-s*6675,0),min(b+1-s*6675,q.shape[1]); q=q[:,i0:i1]; K.append(q[(q>0).all(-1)]/4)
    P[t]=np.concatenate(K); print(t,len(P[t]),"nodes, places",P[t].min(0).round(),P[t].max(0).round(),flush=True)
rng=np.random.default_rng(1)
for n in sys.argv[1:]:
    old,new=f"{R}/{n}.zarr",f"/root/lab/p3/{n}.zarr"; o=[[int(i) for i in c.split(".")] for c in os.listdir(old) if c[0]!="."]; lo=np.min(o,0)*128; hi=np.max(o,0)*128+128
    for t,p in P.items():
        p=p[((p>=lo)&(p<hi)).all(1)]
        if len(p)<50: print(n[-20:],t,"does not touch"); continue
        for r in (0,30,60,90,150):   # voxels of 9.6 um off the turn, any direction: .29, .58, .86, 1.4 mm
            q=p[rng.integers(0,len(p),120000)]; d=rng.normal(size=q.shape); d/=np.linalg.norm(d,axis=1,keepdims=True); q=np.rint(q+d*r+rng.uniform(-3,3,q.shape)).astype(np.int64); q=np.clip(q,0,None); a,b=lab(old,q),lab(new,q); print(n[-20:],t,"%.2f mm off: known before %.4f, after %.4f; ink before %.4f, after %.4f"%(r*.0096,(a>0).mean(),(b>0).mean(),(a>128).mean(),(b>128).mean()),flush=True)
    s=np.array(o)[rng.integers(0,len(o),60)]; ch=0; ad=0
    for c in s:
        f="/".join([old,"%d.%d.%d"%tuple(c)]); g=f.replace(old,new); x=np.frombuffer(Z.decode(open(f,"rb").read()),np.uint8); y=np.frombuffer(Z.decode(open(g,"rb").read()),np.uint8) if os.path.exists(g) else np.zeros_like(x); ch+=((x!=y)&(y!=0)).sum()
    print(n[-20:],"60 chunks: voxels that became something else than unknown:",ch)
