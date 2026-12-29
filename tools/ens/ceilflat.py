"""ceilflat.py PLACES.lst LABELS MAPS TEACH.npz[%WORD][@scan] ..: ceil.py's question asked as ink is read, on the sheet: for every pixel of the readers' surface inside the scored places the hand label there (within 2 voxels along the normal), each reader's answer, and the 3D net's largest answer over 4 voxels on either side of the surface and over both; ours also averaged along the sheet (the readers look over 1.8 mm, the net answers for a cell). PLACES, LABELS, MAPS, TEACH as in ceil.py ("mesh" inside the npz)
Errors by blocks of 512 voxels, 1,000 draws, paired. %WORD: only for the label volumes whose name holds it (two scrolls share no frame). Reading only: nothing of it goes into any training"""
import sys,os,re,numpy as np
from numcodecs import Zstd
from scipy import ndimage as nd
from scipy.stats import rankdata
Z=Zstd()
def box(v,lo,n,sep,edge):
    a=np.zeros(n,np.uint8)
    for k in np.ndindex(*[(lo[i]+n[i]-1)//edge-lo[i]//edge+1 for i in range(3)]):
        k=np.array(k)+lo//edge; f=f"{v}/"+sep.join(map(str,k))
        if (k<0).any() or not os.path.exists(f): continue
        b=np.frombuffer(Z.decode(open(f,"rb").read()),np.uint8).reshape((edge,)*3); s=np.maximum(k*edge,lo); e=np.minimum(k*edge+edge,lo+n); a[tuple(slice(x,y) for x,y in zip(s-lo,e-lo))]=b[tuple(slice(x,y) for x,y in zip(s-k*edge,e-k*edge))]
    return a
def at(v,sep,edge,q):   # the volume at whole voxels q (N,3)
    lo=q.min(0); a=box(v,lo,q.max(0)+1-lo,sep,edge); return a[tuple((q-lo).T)]
def auc(h1,h0): p,q=h1.astype(float),h0.astype(float); return (p*(np.cumsum(q,-1)-q/2)).sum(-1)/np.maximum(p.sum(-1)*q.sum(-1),1)
def main():
    places,labs,maps=sys.argv[1:4]
    PL=[l.split() for l in open(places)]
    for a in sys.argv[4:]:
        f,_,fr=a.partition("@"); f,_,word=f.partition("%"); q=np.load(f); m=q["mesh"].astype(np.float32); ok=(m>0).all(-1); H,W=q["v3"].shape; print("==",f,(H,W),"frame:",fr or "labels")
        ga,gb=[np.gradient(np.where(ok[...,None],m,np.nan),axis=i) for i in (0,1)]; nrm=np.cross(ga,gb); nrm/=np.linalg.norm(nrm,axis=-1,keepdims=True)+1e-9
        yy=(np.arange(H)+.5)*m.shape[0]/H; xx=(np.arange(W)+.5)*m.shape[1]/W   # (pixel -> node, as teach306.py takes it)
        def lift(A,y,x):
            i=np.minimum(y.astype(int),A.shape[0]-2); j=np.minimum(x.astype(int),A.shape[1]-2); a=(y-i)[...,None]; b=(x-j)[...,None]; return A[i,j]*(1-a)*(1-b)+A[i+1,j]*a*(1-b)+A[i,j+1]*(1-a)*b+A[i+1,j+1]*a*b
        lab=np.full((H,W),-1,np.int8); O=np.zeros((12,H,W),np.uint8); blk=np.zeros((H,W),np.int32); got=np.zeros((H,W),bool); lim=m[ok]; used=set(); keep=[]
        for t in PL:
            n=t[7].split("/")[-1]
            if word not in n: continue
            s=t[4].rstrip("/").removesuffix("/0").split("/")[-1]; e=2.4/float(t[6]); p=np.array(t[:3],int)+32; w=min(int(e*768)+1,int(t[3])-64); A=np.array(t[8:20],float).reshape(3,4); inv=np.linalg.inv(A[:,:3]); lo=p+.0; hi=p+w
            N=m if fr=="scan" else (m-A[:,3])@inv.T   # nodes in the scan's voxels
            with np.errstate(invalid="ignore"): I=ok&((N>lo-12)&(N<hi+12)).all(-1)
            if not I.any(): continue
            r=np.argwhere(I); y0,x0=r.min(0); y1,x1=r.max(0); Y=np.flatnonzero((yy>=y0-1)&(yy<=y1+1)&(yy<m.shape[0]-1)); X=np.flatnonzero((xx>=x0-1)&(xx<=x1+1)&(xx<m.shape[1]-1)); g=np.stack(np.meshgrid(yy[Y],xx[X],indexing="ij"),-1); P=lift(m,g[...,0],g[...,1]); V=lift(nrm,g[...,0],g[...,1]); K=lift(ok[...,None].astype(np.float32),g[...,0],g[...,1])[...,0]>.999
            U=P if fr=="scan" else (P-A[:,3])@inv.T; k=K&np.isfinite(V).all(-1)&((U>lo)&(U<hi)).all(-1)
            if not k.any(): continue
            iy,ix=np.nonzero(k); U=U[k]; V=V[k]; V=V if fr=="scan" else V@inv.T; V/=np.linalg.norm(V,axis=1,keepdims=True); iy=Y[iy]; ix=X[ix]; D=np.arange(-4,5)
            v=np.stack([at(maps+"/"+s,"/",int(os.environ.get("EDGE","192")),np.floor(U+d*V+.5).astype(int)) for d in D]); L=np.stack([at(labs+"/"+n,".",128,np.floor((U+d*V)@A[:,:3].T+A[:,3]+.5).astype(int)) for d in (0,-1,1,-2,2)])
            z=np.full(len(U),-1,np.int8)
            for x in L: c=(z<0)&(x>0)&(x!=2); z[c]=(x[c]>127); 
            o=np.stack([v[:5].max(0),v[4:].max(0),v.max(0),*v]); new=~got[iy,ix]; iy,ix,z,o=iy[new],ix[new],z[new],o[:,new]; keep.append((iy,ix,U[new].astype(np.float32),V[new].astype(np.float32),np.full(len(iy),len(keep)),t[4])); lab[iy,ix]=z; O[:,iy,ix]=o; blk[iy,ix]=(p//512)@np.array([1<<20,1<<10,1]); got[iy,ix]=True; used.add(n)
        print("volumes",sorted(used),"pixels inside the places",got.sum(),"labelled",(lab>=0).sum(),"ink %.2f"%(lab[lab>=0]>0).mean())
        ys,xs=np.nonzero(got); 
        if not len(ys): continue
        sl=(slice(ys.min(),ys.max()+1),slice(xs.min(),xs.max()+1)); G=got[sl].astype(np.float32); Q={}
        for r in ("","r"):
            x=[q[k+r].astype(np.float32) for k in ("v3","v4","st")]; h=np.all([u>0 for u in x],0); Q["mean"+r]=np.where(h,sum(x)/3,0); Q.update({k+r:np.where(h,u,0) for k,u in zip(("V3","V4","Studio"),x)})
        know=(lab>=0)&(Q["mean"]>0)&(Q["meanr"]>0); C={k:v[know] for k,v in Q.items()}
        for k,u in zip(("ours before","ours behind","ours both"),O):
            for sg in (0,6,12,20): y=u[sl].astype(np.float32); y=nd.gaussian_filter(y*G,sg)/np.maximum(nd.gaussian_filter(G,sg),1e-3) if sg else y; z=np.zeros((H,W),np.float32); z[sl]=y; C[k+(f" {sg*.00936:.2f} mm" if sg else "")]=z[know]
        t=lab[know]>0; b=np.unique(blk[know],return_inverse=True)[1]; nb=b.max()+1; g=np.random.default_rng(1); w=np.stack([np.bincount(g.integers(0,nb,nb),minlength=nb) for _ in range(1000)]); R={}
        for k,v in C.items():
            c=np.clip(v*4,0,1023).astype(int); h=np.stack([np.bincount(b[t==j]*1024+c[t==j],minlength=nb*1024).reshape(nb,1024) for j in (True,False)]); R[k]=(auc(h[0].sum(0),h[1].sum(0)),auc(w@h[0],w@h[1]),(h[0].sum(0)[:]*0).sum(),v)
        if os.environ.get("HIST"):   # by block: the readers' mean on their better side and ours, ink and blank, for dgap.py
            hh=lambda v: np.stack([np.bincount(b[t==j]*1024+np.clip(v[t==j]*4,0,1023).astype(int),minlength=nb*1024).reshape(nb,1024) for j in (True,False)],1).astype(np.int32); q_=max((C["mean"],C["meanr"]),key=lambda v: auc(*hh(v).sum(0))); np.savez_compressed(os.environ["HIST"],readers=hh(q_),ours=hh(C["ours both"]))
        if os.environ.get("SAVE"):   # the counted pixels with their places in the scan, for ceilface.py
            I=np.full((H,W),-1,np.int32); I[know]=np.arange(know.sum()); y,x,u,v,w_=[np.concatenate([c[j] for c in keep]) for j in range(5)]; j=I[y,x]; s=np.flatnonzero(j>=0); s=s[np.argsort(j[s])]
            np.savez(os.environ["SAVE"],y=y[s],x=x[s],at=u[s],normal=v[s],window=w_[s],scan=np.array([c[5] for c in keep]),ink=t,block=b,readers=C["mean"],readersr=C["meanr"],ours=C["ours both"],deep=O[3:][:,know])   # (deep: the net at -4 .. 4 voxels along the normal)
        base=R["ours both"]; print("pixels counted",know.sum(),"blocks",nb,"ink %.2f"%t.mean())
        for k,(x,B,_,v) in R.items():
            cut=np.quantile(v[~t],.95); print(f"  {k:22s} {x:.3f} +- {B.std():.3f}   less ours both {x-base[0]:+.3f} +- {(B-base[1]).std():.3f}   ink found at 5 % of the blank {(v[t]>cut).mean():.2f}")
        for r in ("","r"):   # the net against the readers' own marks on the same surface, labelled by hand or not: as it is judged on PHerc0211 and 1447
            M=(Q["mean"+r]-1)/254; a=got&(M>=.56)&(O[2]>0); z=got&(Q["mean"+r]>0)&(M<=.30)&(O[2]>0)
            if a.sum()<1000: continue
            hh=[np.bincount(blk[c]%1009*256+O[2][c],minlength=1009*256).reshape(1009,256) for c in (a,z)]; J=np.flatnonzero(hh[0].sum(1)+hh[1].sum(1)); g=np.random.default_rng(1); w=np.stack([np.bincount(g.integers(0,len(J),len(J)),minlength=len(J)) for _ in range(1000)]); print(f"  ours both against the readers' marks{' (reversed)' if r else ''}: {auc(hh[0].sum(0),hh[1].sum(0)):.3f} +- {auc(w@hh[0][J],w@hh[1][J]).std():.3f}, marks' ink {a.sum()/(a.sum()+z.sum()):.2f} of {a.sum()+z.sum()} pixels")
            p=M[know]; u=C["ours both"]; print("   where the hands' ink and blank lie in the readers' mean, and what ours says there: "+"; ".join(f"{lo:.2f}-{hi:.2f}: ink {(s&t).sum()/t.sum():.2f} (ours {u[s&t].mean()/255 if (s&t).any() else 0:.2f}), blank {(s&~t).sum()/(~t).sum():.2f} (ours {u[s&~t].mean()/255 if (s&~t).any() else 0:.2f})" for lo,hi in ((0,.1),(.1,.2),(.2,.276),(.276,.4),(.4,.56),(.56,.76),(.76,1.01)) for s in [(p>=lo)&(p<hi)]))
            one=lambda v: auc(*[np.bincount(np.clip(v[t==j]*1023,0,1023).astype(int),minlength=1024) for j in (True,False)]); print(f"   the readers' mean against the hands: {one(p):.3f}; as it is taught (.276 and under blank, .76 and over ink) {one(np.clip((p-.276)/.484,0,1)):.3f}; cut at .30/.56 {one(np.where(p>=.56,1,np.where(p<=.3,0,.5))):.3f}")
            S=[]   # inside a block: is it the level of whole places that is off, or the order inside them?
            for j in range(nb):
                s=b==j; n1,n0=(s&t).sum(),(s&~t).sum()
                if min(n1,n0)<300: continue
                f=lambda v: auc(*[np.bincount(np.clip(v[s&(t==e)]*4,0,1023).astype(int),minlength=1024) for e in (True,False)]); S.append((min(n1,n0),f(C["mean"+r]),f(u),f(C["ours both 0.11 mm"]),np.corrcoef(p[s],u[s])[0,1]))
            S=np.array(S); w_=S[:,0]/S[:,0].sum(); print(f"   inside blocks with both ({len(S)}): the readers' mean {w_@S[:,1]:.3f}, ours {w_@S[:,2]:.3f}, ours over .11 mm {w_@S[:,3]:.3f}; correlation of the two there {w_@S[:,4]:.2f}; over all labelled pixels {np.corrcoef(p,u)[0,1]:.2f}")
            print("   block by block (pixels of the rarer kind, readers, ours, correlation):"," ".join(f"{int(x[0])}:{x[1]:.2f}/{x[2]:.2f}/{x[4]:.2f}" for x in S[np.argsort(-S[:,0])][:16]))
if __name__=="__main__": main()
