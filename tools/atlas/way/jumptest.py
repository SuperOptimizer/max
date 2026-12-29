"""jumptest.py ID LAYERS MAPS OUT.json: are the ink readers less of one mind on ground near a jump of the count? (28 December 2026; rule written before: cut only where r is lower by over .1 and by two errors on two scrolls; if a narrower band alone is worse, that band.)
LAYERS: folder with s.jump.u8.zst and s.txt; MAPS: folder with the maps (parquet). Maps in blocks of 4 pixels (.0375 mm). Bands by the distance to the jump (the layer reaches 2 mm: distance = 2 mm less the depth inside the marked ground). For each band the unmarked ground is weighed to the same shares of distance from holes (ground not counted, .3 .6 1 2 4 mm). r: mean of the three pairs, pooled; raw, and after taking off the mean over 1.75 mm. Errors: jackknife over blocks of 5 cm of the strip"""
import sys,glob,json,numpy as np,pyarrow.parquet as pq,zstandard; from scipy import ndimage as ndi
i,D,maps,out=sys.argv[1:5]; PX=9.362e-3*4; h,w=map(int,open(D+"/s.txt").read().split()[:2]); M=np.frombuffer(zstandard.ZstdDecompressor().stream_reader(open(D+"/s.jump.u8.zst","rb")).read(),"u1").reshape(h,w)>0
F=[]
for p in sorted(glob.glob(maps+"/*.parquet")):
    try: t=pq.read_table(p,columns=["top","left","height","width"]).to_pydict()
    except Exception: continue
    F+=[(p,k,*v) for k,v in enumerate(zip(t["top"],t["left"],t["height"],t["width"]))]
B=np.array([f[2:] for f in F]); W=1600; H=2*h; c0,c1=B[:,1].min()//4,(B[:,1]+B[:,3]).max()//4; m=60; K=("v3_core","v4_core","st_core"); HB=np.array([.3,.6,1,2,4]); BN=["over the jump, 0 - .5 mm",".5 - 1 mm","1 - 1.5 mm","1.5 - 2 mm","marked, all","unmarked"]; S={}; cache={}
def tab(p):
    if p not in cache:
        if len(cache)>40: cache.pop(next(iter(cache)))
        cache[p]=pq.read_table(p,columns=[*K,"mask"])
    return cache[p]
def hp(v,ok):
    n=round(1.75/PX); a=ndi.uniform_filter(np.where(ok,v,0),n); b=ndi.uniform_filter(ok.astype("f4"),n); return v-a/np.maximum(b,1e-3)
for x0 in range(int(c0),int(c1),W):
    X0=x0-m; X1=x0+W+m; j=np.flatnonzero((B[:,1]<X1*4)&(B[:,1]+B[:,3]>X0*4))
    if not len(j): continue
    V=np.zeros((3,H,X1-X0),"f4"); ok=np.zeros((H,X1-X0),bool)
    for k in j:
        p,q,t,l,a,b=F[k]; T=tab(p); g=[np.frombuffer(T.column(n)[q].as_buffer(),"u1").reshape(a,b) for n in K]; o=np.frombuffer(T.column("mask")[q].as_buffer(),"u1").reshape(a,b)==2; a4,b4=a//4,b//4; bl=lambda z:z[:a4*4,:b4*4].reshape(a4,4,b4,4).mean((1,3)); y,x=t//4,l//4-X0; s0,s1=max(0,-x),min(b4,X1-X0-x)
        if s1<=s0: continue
        O=bl(o)>.99; e=min(a4,H-y); ok[y:y+e,x+s0:x+s1]|=O[:e,s0:s1]
        for n in range(3): u=V[n,y:y+e,x+s0:x+s1]; u[O[:e,s0:s1]]=bl((g[n].astype("f4")-1)/254)[:e,s0:s1][O[:e,s0:s1]]
    if ok.sum()<500: continue
    hole=ndi.distance_transform_edt(ok)*PX; a,b=max(0,X0//2-4),min(w,X1//2+4); mk=np.zeros((h,X1//2+4-(X0//2-4)),bool); mk[:,a-(X0//2-4):b-(X0//2-4)]=M[:,a:b]; mk=np.kron(mk,np.ones((2,2),bool)); off=X0-2*(X0//2-4); dep=(ndi.distance_transform_edt(mk)*PX)[:,off:off+X1-X0]; mk=mk[:,off:off+X1-X0]
    U=np.stack([hp(v,ok) for v in V]); inn=np.zeros_like(ok); inn[:,m:m+W]=1; hb=np.searchsorted(HB,hole); d=2-dep; band=np.where(~mk,5,np.clip(np.floor(d/.5),0,3)).astype(int); blk=(np.arange(X0,X1)*PX/10/5).astype(int)[None].repeat(H,0); s=ok&inn
    ix=blk[s]*36+band[s]*6+hb[s]; u,inv=np.unique(ix,return_inverse=True)
    for nm,Z in (("raw",V),("fine",U)):
        z=Z[:,s].astype("f8"); st=[np.bincount(inv,minlength=len(u))]+[np.bincount(inv,z[k]) for k in range(3)]+[np.bincount(inv,z[k]*z[l]) for k in range(3) for l in range(k,3)]+[np.bincount(inv,(V[:,s].mean(0)>.5).astype("f8"))]
        for r,k in enumerate(u.tolist()): S[nm,k]=S.get((nm,k),0)+np.array([q[r] for q in st],"f8")
def R(T):   # T: moments, weighed
    n=T[0]; mu=T[1:4]/n; c=T[4:10]/n; G={(0,0):c[0],(0,1):c[1],(0,2):c[2],(1,1):c[3],(1,2):c[4],(2,2):c[5]}; v=[G[k,k]-mu[k]**2 for k in range(3)]; return np.mean([(G[a,b]-mu[a]*mu[b])/np.sqrt(max(v[a]*v[b],1e-12)) for a,b in ((0,1),(0,2),(1,2))])
blocks=sorted({k//36 for _,k in S}); res={"id":i,"cm2":0}
for nm in ("raw","fine"):
    A=np.zeros((len(blocks),6,6,11))
    for (n,k),v in S.items():
        if n==nm: A[blocks.index(k//36),k%36//6,k%6]+=v
    def val(A):
        o=[]
        for b in range(5):
            t=A[b] if b<4 else A[:4].sum(0); u=A[5]; share=t[:,0]/max(t[:,0].sum(),1); un=np.where(u[:,0]>0,u[:,0],1); uw=(u/un[:,None]*share[:,None])
            o.append((R(t.sum(0)),R(uw.sum(0)/max(share[u[:,0]>0].sum(),1e-9)),t[:,10].sum()/max(t[:,0].sum(),1),uw[:,10].sum()) if t[:,0].sum()>100 else (np.nan,)*4)
        return np.array(o)
    al=A.sum(0); v=val(al); J=np.array([val(al-A[k]) for k in range(len(blocks))]); n=len(blocks); D=J[...,0]-J[...,1]; se=np.sqrt((n-1)/n*((D-D.mean(0))**2).sum(0)); cm=al[:,:,0].sum(1)*(PX/10)**2
    for b in range(5): print(f"{i} {nm:4s} {BN[b]:26s} {(cm[b] if b<4 else cm[:4].sum()):7.0f} cm2  r marked {v[b,0]:.3f}  unmarked at the same distance from holes {v[b,1]:.3f}  difference {v[b,0]-v[b,1]:+.3f} +- {se[b]:.3f}  | over .5: {v[b,2]:.3f} / {v[b,3]:.3f}",flush=True); res[nm+str(b)]=[float(q) for q in (*v[b],se[b],cm[b] if b<4 else cm[:4].sum())]
    if nm=="raw": print(f"{i} unmarked {cm[5]:.0f} cm2, {n} blocks",flush=True)
json.dump(res,open(out,"w"))
