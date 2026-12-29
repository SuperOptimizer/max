"""readlayers.py pts | core S RAW Z Y X | layers | score NET..: which layers beside a sheet a map should read (docs/ink-train.md, "Which layers should a map read?"). In a working folder of its own; between pts and layers: faults.py at, pack.py get, read.sh
pts: g-GROUND.npz (points on the written face with their hand label, normals out of the papyrus) and windows.tsv, windows of 256 cells of 9.6 um whose inner 208 cover them. core: the middle of the papyrus by height from the scan's level 5 (max/out/box ZARR/5 0 0 0 Z Y X RAW): core-S.npy, for the side of 0306b and 0343
layers: L-GROUND-NET.npy, the net's answer at layers -11..11 (9.36 um) of each point; score: the readings, the surface moved, errors by blocks"""
import sys,os,glob,json,collections,numpy as np
import faults as Fa
from scipy.spatial import cKDTree
from scipy import ndimage as ndi
P4="PHercParis4/volumes/20260411134726-2.400um-0.2m-78keV-masked.zarr"
PAIR={"0306b":("set8/all-pherc0306b-v3.zarr",Fa.H0+"labels/"),"0343":("set8/pherc0343-chen.zarr",Fa.H0+"labels/")}
def lab(z):
    from numcodecs import Zstd
    V=[];T=[]; B=json.load(open(z+"/.zarray"))["chunks"]
    for f in glob.glob(z+"/*.*.*"):
        k=np.array([int(x) for x in os.path.basename(f).split(".")]); b=np.frombuffer(Zstd().decode(open(f,"rb").read()),np.uint8).reshape(B); i=np.argwhere((b==1)|(b>128)); V.append(i+k*B); T.append(b[tuple(i.T)]>128)
    return np.concatenate(V).astype(float),np.concatenate(T)
def pts():
    W=open("windows.tsv","w",newline="\n"); sys.path.insert(0,Fa.I+"max/tools"); from p4h import surf,R
    O={l.split("\t")[0]:np.array(list(map(float,l.split("\t")[1:4]))) for l in open(Fa.I+"max/data/p4h-boxes.tsv")}; Q=[];N=[];Y=[];B=[]
    def win(s,scan,um,q,us):
        h=208*9.6/us; k=np.floor((q-q.min(0))/h).astype(int); n=0
        for c in np.unique(k,axis=0): m=(k==c).all(1); lo,hi=q[m].min(0),q[m].max(0); n+=1; W.write("\t".join([f"R{n:03d}",s,scan,"%.3f"%um,*("%.1f"%v for v in (lo+hi)/2)])+"\n")
        print(s,n,"windows",flush=True)
    for b in range(4):
        p,n,i=surf(Fa.I+f"tr/p4h/b{b}/p4h-b{b}"); q=O[f"b{b}"]+(p+2.5*n)*R; Q.append(q);N.append(n);Y.append(i);B.append(np.floor(q/128).astype(int)@[1,1000,1000000]+b*10**10); win(f"p4h{b}.x",P4,2.4,q,9.6)
    np.savez_compressed("g-p4h.npz",q=np.concatenate(Q).astype(np.float32),n=np.concatenate(N).astype(np.float32),y=np.concatenate(Y),b=np.concatenate(B),us=9.6,scan=P4)
    for s,(z,L) in PAIR.items():
        l=[l.rstrip().split("\t") for l in open(Fa.I+"ph2/win-val.tsv") if l.startswith(s+"\t")][0]; scan,um=l[1],float(l[2]); M=np.array(l[7:19],float).reshape(3,4); v,y=lab(L+z); t=cKDTree(v); sub=v[np.random.default_rng(1).random(len(v))<min(1,3e5/len(v))]
        g=np.floor(v/4).astype(int); u,first=np.unique(g,axis=0,return_index=True); C=v[first]; nn=np.zeros((len(C),3)); th=np.full(len(C),9.); J=t.query_ball_point(C,12,workers=4)
        for a,j in enumerate(J):
            if len(j)<60: continue
            x=v[j[::max(1,len(j)//400)]]; x=x-x.mean(0); e,E=np.linalg.eigh(x.T@x/len(x)); th[a]=np.sqrt(max(e[0],0)); nn[a]=E[:,0]*(1 if e[1]>9 else 0)
        ok=(th<1.5)&(np.abs(nn).sum(1)>0); print(s,"labelled voxels",len(v),"ink %.3f"%y.mean(),"places with a plane %.3f"%ok.mean()); d,i=cKDTree(C[ok]).query(v,distance_upper_bound=8); g=np.isfinite(d); q=v[g]@M[:,:3].T+M[:,3]; n=nn[ok][i[g]]@M[:,:3].T; n/=np.linalg.norm(n,axis=1,keepdims=True); np.savez_compressed(f"raw-{s}.npz",q=q.astype(np.float32),n=n.astype(np.float32),y=y[g],us=um,scan=scan); win(f"{s}.x",scan,um,q,um)
def core(s,f,z,y,x):
    h=(int(z),int(y),int(x)); m=np.fromfile(f,np.uint8).reshape(h)>0; g=np.mgrid[:h[1],:h[2]]; c=np.full((h[0],2),np.nan)
    for k in np.flatnonzero(m.sum((1,2))>200): c[k]=[v[m[k]].mean() for v in g]
    np.save(f"core-{s}.npy",c)
def side(s,us,q,n):
    """the normals turned to the scroll's core (core-S.npy: the middle of the scan's level 5 by height); where that is unclear, as the nearest place where it is clear"""
    c=np.load(f"core-{s}.npy"); k=np.clip((q[:,0]/32).astype(int),0,len(c)-1); r=c[k]-q[:,1:]/32; cs=(n[:,1:]*r).sum(1)/np.linalg.norm(r,axis=1); n=n*np.where(cs<0,-1,1)[:,None]; w=np.flatnonzero(np.abs(cs)<.5); g=np.flatnonzero(np.abs(cs)>=.5); _,i=cKDTree(q[g]).query(q[w]); f=(n[w]*n[g[i]]).sum(1)<0; n[w[f]]*=-1; print(s,"side unclear %.3f, turned by the neighbour %.4f"%(len(w)/len(q),f.sum()/len(q))); return n
def layers():
    R=Fa.raws(); W=Fa.rows()
    for g in (os.environ.get("G","p4h,0306b,0343").split(",")):
        if os.path.exists(f"g-{g}.npz") : d=dict(np.load(f"g-{g}.npz"))
        else:
            d=dict(np.load(f"raw-{g}.npz")); r=np.random.default_rng(1).permutation(len(d["y"]))[:600000]; d["q"],d["n"],d["y"]=[d[k][r] for k in "qny"]; d["n"]=side(g,float(d["us"]),d["q"].astype(float),d["n"].astype(float)).astype(np.float32); d["b"]=np.floor(d["q"]/512).astype(int)@[1,1000,1000000]; np.savez_compressed(f"g-{g}.npz",**d)
        us=float(d["us"]); us=us if us>4 else us*4; q,n=d["q"].astype(float),d["n"].astype(float); n/=np.linalg.norm(n,axis=1,keepdims=True); scan=str(d["scan"]).split("/")[-1]
        for net in ("n24","n96"):
            o=f"L-{g}-{net}.npy"
            if os.path.exists(o) or (net,scan) not in R: continue
            L=np.full((23,len(q)),np.nan,np.float32); free=np.ones(len(q),bool)
            for w,s,sc,um,z,y,x in W:
                if sc.split("/")[-1]!=scan: continue
                c=np.array([z,y,x],float); m=np.flatnonzero(free&(np.abs(q-c)<104*9.6/us+.6).all(1)); a0=c-127.5*9.6/us; f=[t for t in R[(net,scan)] if np.abs(np.array(t[3:6],float)-a0).max()<2]
                if not len(m) or not f: continue
                t=f[0]; z0=np.array(t[3:6],float); v=np.fromfile(f"raw/{net}/{scan}/{t[0]}.{t[1]}.{t[2]}.u8",np.uint8).reshape(256,256,256); v=np.where(v>0,1/(1+np.exp(-(v.astype(np.float32)-128)/16)),0).astype(np.float32); free[m]=False
                for k in range(23): L[k,m]=ndi.map_coordinates(v,((q[m]+n[m]*(k-11)*9.36/us-z0)*us/9.6).T,order=1)
            np.save(o,L); print(g,net,"points",len(q),"read %.4f"%(~free).mean(),flush=True)
def auc(s,t):
    from scipy.stats import rankdata
    r=rankdata(s); a=t.sum(); return (r[t].sum()-a*(a+1)/2)/(a*(len(t)-a))
def read(L,sh):
    """the readings A..D of layers -11..11 with the surface sh layers (a number, or one a point) out of place"""
    p=np.arange(L.shape[1]); M=np.empty_like(L); M[1:-1]=(L[:-2]+L[1:-1]+L[2:])/3; M[0]=M[1]; M[-1]=M[-2]; sh=np.broadcast_to(np.asarray(sh,np.float32),p.shape)
    def at(V,k): u=np.clip(k+sh+11,0,22-1e-3); i=u.astype(int); f=(u-i).astype(np.float32); return V[i,p]*(1-f)+V[i+1,p]*f
    return {"A -6..6":np.max([at(M,k) for k in range(-6,7)],0),"B -1..3":np.max([at(M,k) for k in range(-1,4)],0),"C -3..5":np.max([at(M,k) for k in range(-3,6)],0),"D mean 1..5":np.mean([at(L,k) for k in range(1,6)],0),"layer 1":at(L,1),"uw -2..2":np.max([at(L,k) for k in range(-2,3)],0)}
def wave(d,us):
    q=d["q"].astype(float)*us/1000; n=d["n"].astype(float); r=np.random.default_rng(3); o=np.zeros(len(q))
    for b in np.unique(d["b"]):
        m=d["b"]==b; e,E=np.linalg.eigh(n[m].T@n[m]); a=r.uniform(0,np.pi); u,v=np.cos(a)*E[:,0]+np.sin(a)*E[:,1],-np.sin(a)*E[:,0]+np.cos(a)*E[:,1]; f=r.uniform(0,2*np.pi,2); o[m]=2*(np.sin(2*np.pi*q[m]@u+f[0])+np.sin(2*np.pi*q[m]@v+f[1]))
    return o.astype(np.float32)
NB=512
def hist(s,t,bi,nb,e): return np.bincount(bi*NB*2+t*NB+np.clip(np.searchsorted(e,s),0,NB-1),minlength=nb*NB*2).reshape(nb,2,NB).astype(float)
def nums(H):   # (.., 2, NB) -> found at 5 % of the blank, auc
    q,p=H[...,0,:],H[...,1,:]; cq=np.cumsum(q[...,::-1],-1)/q.sum(-1,keepdims=True); cp=np.cumsum(p[...,::-1],-1)/p.sum(-1,keepdims=True); i=np.clip((cq<=.05).sum(-1)-1,0,NB-2); g=lambda v,k:np.take_along_axis(v,k[...,None],-1)[...,0]; a,b=g(cq,i),g(cq,i+1); F=g(cp,i)+(g(cp,i+1)-g(cp,i))*np.clip((.05-a)/np.maximum(b-a,1e-12),0,1); return F,(p*(np.cumsum(q,-1)-q/2)).sum(-1)/np.maximum(p.sum(-1)*q.sum(-1),1)
def score(nets):
    for net in nets:
        S={}
        for g in (os.environ.get("G","p4h,0306b,0343").split(",")):
            if not os.path.exists(f"L-{g}-{net}.npy"): continue
            d=dict(np.load(f"g-{g}.npz")); L=np.load(f"L-{g}-{net}.npy"); us=float(d["us"]); us=us if us>4 else us*4; ok=np.isfinite(L).all(0); L=L[:,ok]; d={k:(v[ok] if v.ndim and len(v)==len(ok) else v) for k,v in d.items()}; y=d["y"].astype(int); _,bi=np.unique(d["b"],return_inverse=True); nb=bi.max()+1; r=np.random.default_rng(5); w=np.stack([np.bincount(r.integers(0,nb,nb),minlength=nb) for _ in range(1000)]).astype(float); w=np.concatenate([np.ones((1,nb)),w])
            print(net,g,"points",len(y),"ink %.3f"%y.mean(),"blocks",nb,flush=True); X=[]
            for nm,sh in (("right",(0,)),("2 off",(-2,2)),("4 off",(-4,4)),("wave",(wave(d,us),)),("-4",(-4,)),("-2",(-2,)),("+2",(2,)),("+4",(4,))):
                T=collections.defaultdict(list)
                for s in sh:
                    for k,v in read(L,s).items(): e=np.quantile(v,np.linspace(0,1,NB+1)[1:-1]); H=hist(v,y,bi,nb,e); T[k].append(np.stack(nums(np.tensordot(w,H,1))))
                for k,v in T.items(): S[(g,nm,k)]=np.mean(v,0)
        for nm in ("right","2 off","4 off","wave","-4","-2","+2","+4"):
            for k in ("A -6..6","B -1..3","C -3..5","D mean 1..5","layer 1","uw -2..2"):
                G=[S.get((g,nm,k)) for g in ("p4h","0306b","0343")]; B=[S.get((g,nm,"B -1..3")) for g in ("p4h","0306b","0343")]
                c=[("%.3f/%.3f"%(v[0,0],v[1,0]) if v is not None else "-") for v in G]
                def both(V): p=V[0]; q=None if V[1] is None else (V[1]+V[2])/2; return p if q is None else (p+q)/2
                m=both(G); dd=m-both(B); print(f"{net} {nm:6s} {k:12s} found@5%/AUC p4h {c[0]} 0306B {c[1]} 0343 {c[2]} | both {m[0,0]:.3f}/{m[1,0]:.3f} | less B {dd[0,0]:+.3f} +- {dd[0,1:].std():.3f}, AUC {dd[1,0]:+.3f} +- {dd[1,1:].std():.3f}")
if __name__=="__main__":
    m=sys.argv[1]
    if m=="pts": pts()
    elif m=="core": core(*sys.argv[2:])
    elif m=="layers": layers()
    else: score(sys.argv[2:])
