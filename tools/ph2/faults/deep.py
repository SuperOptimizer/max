"""deep.py: for the windows that are counted (pts/), our two nets' answers layer by layer beside the sheet: deep/WINDOW.npz, 15 layers of 9.36 um a point, -7 .. +7 along the normal (+ towards the written face), u8; the points are those of pts/"""
import glob,os,sys,numpy as np,scipy.ndimage as ndi
import faults as Fa
from concurrent.futures import ProcessPoolExecutor
def one(a):
    f,r,R=a; k=os.path.basename(f)[:-4]; o=f"deep/{k}.npz"
    if os.path.exists(o) and os.path.getmtime(o)>os.path.getmtime(f): return k
    s=k.rsplit(".",1)[0]; w,_,scan,um,z,y,x=r; n=scan.split("/")[-1]; c=np.array([z,y,x],float); um=float(um); us=4*um if um<4 else um; a0=c-127.5*9.6/us; z_=np.load(f); ij,sh=z_["ij"].astype(int),z_["sheet"]; V={}; st0=s.split(".")[0]; hv=104*9.6/us
    for net in ("n24","n96"):
        for t in R.get((net,n),[]):
            z0=np.array(t[3:6],float)
            if np.abs(z0-a0).max()<2: V[net]=(np.fromfile(f"raw/{net}/{n}/{t[0]}.{t[1]}.{t[2]}.u8",np.uint8).reshape(256,256,256),z0)
    O={net:np.zeros((15,len(ij)),np.uint8) for net in V}; O["normal"]=np.zeros((len(ij),3),np.float32); names={int(os.path.basename(g)[1:-4]):os.path.basename(g)[:-4] for g in glob.glob(Fa.EB+s+"/s*.npz") if os.path.basename(g)[1:-4].isdigit()}
    for q in np.unique(sh):
        p,at=Fa.sheet(s,names[int(q)]); ok=np.isfinite(p).all(-1); ins=ok&(np.abs(np.nan_to_num(p,nan=1e9)-c)<hv).all(-1); i,j=np.nonzero(ins); i0,i1,j0,j1=max(i.min()-3,0),min(i.max()+4,p.shape[0]),max(j.min()-3,0),min(j.max()+4,p.shape[1]); P=p[i0:i1,j0:j1]; k0=ok[i0:i1,j0:j1]
        wt=np.maximum(ndi.gaussian_filter(k0.astype(float),1.2),.02)[...,None]; e=np.stack([ndi.gaussian_filter(np.where(k0,P[...,d],0),1.2) for d in range(3)],-1)/wt; N=np.cross(np.gradient(e,axis=0),np.gradient(e,axis=1)); N/=np.maximum(np.linalg.norm(N,axis=-1,keepdims=True),1e-9); N*=1 if st0 in Fa.FWD else -1
        u=max(1,int(round(at[6]*us/9.36/5))); m=np.flatnonzero(sh==q); Y=[ij[m,0]/u,ij[m,1]/u]; up=lambda v:ndi.map_coordinates(np.nan_to_num(v),Y,order=1); Q=np.stack([up(P[...,d]) for d in range(3)],-1); M=np.stack([up(N[...,d]) for d in range(3)],-1); O["normal"][m]=M; assert np.abs(Q-z_["pos"][m]).max()<.01,(k,q)
        for net,(v,z0) in V.items():
            for d in range(-7,8): O[net][d+7,m]=v[tuple(np.clip(np.rint((Q+M*d*9.6/us-z0)*us/9.6).astype(int),0,255).T)]
    os.makedirs("deep",exist_ok=True); np.savez_compressed(o,**O); return k
if __name__=="__main__":
    W={f"{r[1]}.{r[0]}":r for r in Fa.rows()}; R=Fa.raws(); L=[f for f in sorted(glob.glob("pts/*.npz")) if not f.endswith(".t.npz")]
    with ProcessPoolExecutor(int(os.environ.get("P","4"))) as e:
        n=0
        for k in e.map(one,[(f,W[os.path.basename(f)[:-4]],{t:v for t,v in R.items() if t[1]==W[os.path.basename(f)[:-4]][2].split("/")[-1]}) for f in L],chunksize=4): n+=1
    print(n,"windows")
