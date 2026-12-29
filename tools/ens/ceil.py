"""ceil.py PLACES.lst LABELS MAPS TEACH.npz[%WORD][@MESH] ..: what the 2D readers say on the very cells of hand-labelled ground that the 3D net is judged on (PHerc0306B, 0343: first24's records, unseen.py), beside the net there. PLACES: the scored places (val.lst); LABELS: the folder with their label volumes; MAPS: the net's maps on the scans' voxels (infer), a folder for each scan
TEACH.npz: v3 v4 st (and v3r v4r str, the layers in reverse order), 1 + 254 p by pixel, 0 not read, over the mesh in it ("mesh", z y x by node) or in MESH/z.tif y.tif x.tif, in the voxels of the labels, or of the scan with TEACH.npz@scan. A cell takes the value of the nearest pixel within 4 voxels. Counted: cells that every reader has read; errors by blocks of 512 voxels, 2,000 draws, paired.
%WORD: only for the label volumes whose name holds it (two scrolls share no frame). Reading only: nothing of it goes into any training"""
import sys,os,numpy as np,collections
from numcodecs import Zstd
from scipy.spatial import cKDTree
from scipy.stats import rankdata
places,labs,maps=sys.argv[1:4]; Z=Zstd(); E=collections.defaultdict(dict)
def auc(s,t): r=rankdata(s); n=t.sum(); return (r[t].sum()-n*(n+1)/2)/(n*(len(t)-n))
def box(v,lo,n,sep,edge):
    a=np.zeros(n,np.uint8)
    for k in np.ndindex(*[(lo[i]+n[i]-1)//edge-lo[i]//edge+1 for i in range(3)]):
        k=np.array(k)+lo//edge; f=f"{v}/"+sep.join(map(str,k))
        if (k<0).any() or not os.path.exists(f): continue
        b=np.frombuffer(Z.decode(open(f,"rb").read()),np.uint8).reshape((edge,)*3); s=np.maximum(k*edge,lo); e=np.minimum(k*edge+edge,lo+n); a[tuple(slice(x,y) for x,y in zip(s-lo,e-lo))]=b[tuple(slice(x,y) for x,y in zip(s-k*edge,e-k*edge))]
    return a
def pixels(f,d,U=10):
    q=np.load(f); m=q["mesh"] if "mesh" in q.files else np.stack([__import__("tifffile").imread(f"{d}/{c}.tif").astype(np.float32) for c in "zyx"],-1); ok=(m>0).all(-1); H,W=q["v3"].shape; g=ok[:-1,:-1]&ok[1:,:-1]&ok[:-1,1:]&ok[1:,1:]; I=np.argwhere(g); a,b=np.meshgrid((np.arange(U)+.5)/U,(np.arange(U)+.5)/U,indexing="ij"); a=a.ravel(); b=b.ravel(); P=[]; Y=[]
    for s in range(0,len(I),20000):
        i,j=I[s:s+20000].T; w=lambda u: u[:,None,:]; P.append((w(m[i,j])*((1-a)*(1-b))[None,:,None]+w(m[i+1,j])*(a*(1-b))[None,:,None]+w(m[i,j+1])*((1-a)*b)[None,:,None]+w(m[i+1,j+1])*(a*b)[None,:,None]).reshape(-1,3).astype(np.float32)); Y.append(np.stack([((i[:,None]+a)*H/m.shape[0]).ravel(),((j[:,None]+b)*W/m.shape[1]).ravel()],-1).astype(np.int32))
    return np.concatenate(P),np.concatenate(Y),{k:q[k] for k in q.files if q[k].shape==(H,W)}
L=[l.split() for l in open(places)]; T=[]
for a in sys.argv[4:]:
    f,_,d=a.partition("@"); f,_,word=f.partition("%"); P,Y,Q=pixels(f,d); T.append((int(d=="scan"),word,cKDTree(P),Y,Q)); print(f,len(P),"pixels",list(Q))
R=collections.defaultdict(list)
for t in L:
    n=t[7].split("/")[-1]; s=t[4].rstrip("/").removesuffix("/0").split("/")[-1]; um=float(t[6]); at=np.array(t[:3],int)+32; e=2.4/um; c=.5*(int(t[3])-65)+.5+e*(4*np.arange(32,224)+2-512); p=np.clip(np.floor(c+.5),0,int(t[3])-66).astype(int); A=np.array(t[8:20],float).reshape(3,4)
    u=np.stack(np.meshgrid(c,c,c,indexing="ij"),-1)+at; g=u@A[:,:3].T+A[:,3]; q=np.floor(g+.5).astype(int); lo=q.reshape(-1,3).min(0); hi=q.reshape(-1,3).max(0)+1
    x=box(labs+"/"+n,lo,hi-lo,".",128)[tuple((q-lo).reshape(-1,3).T)]; ink=x>127; bl=(x==1)|((x>2)&(x<14)); k=np.flatnonzero(ink|bl)
    if not len(k): continue
    v=box(maps+"/"+s,at+p[0],np.full(3,p[-1]-p[0]+1),"/",192)[np.ix_(p-p[0],p-p[0],p-p[0])].ravel()[k]; w=(g.reshape(-1,3)[k],u.reshape(-1,3)[k])
    for o,word,tr,Y,Q in T:
        if word not in n: continue
        d,i=tr.query(w[o],distance_upper_bound=4,workers=8); m=np.isfinite(d); 
        if not m.any(): continue
        y=Y[i[m]]; D={u:a[y[:,0].clip(0,a.shape[0]-1),y[:,1].clip(0,a.shape[1]-1)] for u,a in Q.items()}; R[n].append((ink[k][m],v[m],D,np.full(m.sum(),(at//512)@np.array([1<<20,1<<10,1])),len(k)))
for n,X in R.items():
    t=np.concatenate([x[0] for x in X]); o=np.concatenate([x[1] for x in X]).astype(float); b=np.unique(np.concatenate([x[3] for x in X]),return_inverse=True)[1]; print(n,"cells by a read surface",len(t),"in",len(X),"places,",b.max()+1,"blocks, ink %.2f"%t.mean())
    for r in ("","r"):
        K=[u for u in ("v3","v4","st") if u+r in X[0][2]]; V={u:np.concatenate([x[2][u+r] for x in X]).astype(float) for u in K}; h=np.all([V[u]>0 for u in K],0); V["mean"]=sum(V[u] for u in K)
        if h.sum()<1000 or t[h].all() or not t[h].any(): print("  nothing"); continue
        V["ours"]=o; J=np.unique(b[h]); g=np.random.default_rng(1); at_=[np.flatnonzero(h&(b==j)) for j in J]; S=[np.concatenate([at_[i] for i in g.integers(0,len(J),len(J))]) for _ in range(200)]
        S=[s for s in S if t[s].any() and not t[s].all()]; B={u:np.array([auc(a[s],t[s]) for s in S]) for u,a in V.items()}
        print("  layers","reversed" if r else "as they are","cells",h.sum(),"; ".join("%s %.3f +- %.3f (less ours %+.3f +- %.3f)"%(u,auc(V[u][h],t[h]),B[u].std(),auc(V[u][h],t[h])-auc(o[h],t[h]),(B[u]-B["ours"]).std()) for u in V))
