"""nextturn.py NUM C0 C1 [outer]: check 3 of WRITING0211 (WITNESS1447 part 7c, for any strip): the mean of the three nets on one turn against the next turn's, laid on it through the scan (nearest node .4 to 1.6 turns further out, within 4.5 mm). Highest correlation at shifts up to 3 mm; by chance the same with the other map moved 12 to 60 mm in rows, 40 times. And stroke by stroke: marks over .5 of .15 mm2 and more, the share of them more than half covered by marks of the next turn, against the same with those moved"""
import sys,numpy as np,scipy.ndimage as ndi; sys.path.insert(0,"strips"); from win import *; from scipy.spatial import cKDTree
N,c0,c1=sys.argv[1],*map(int,sys.argv[2:4]); side="outer" if "outer" in sys.argv else "core"; s=Strip(N); um=s.um; G0=np.load(f"strips/{N}/geo/s.g.npy",mmap_mode="r"); H=G0.shape[0]//2*2; Z=np.load(f"strips/{N}/geo/s.xyz.npy",mmap_mode="r"); CL=np.loadtxt(f"strips/{N}/geo/centre.txt")
n=um*8e-3; g0=int(round(8*um/9.362*8)) 
def nodes(a,b):
    v=s.get(a,b,0,H,side); f=s.f; h,w=v.shape; y=(np.arange(h)/f).astype(int).clip(0,H-1); x=(np.arange(w)/f).astype(int).clip(0,b-a-1); k=np.isfinite(v); m=y[:,None]*(b-a)+x[None]; q=np.bincount(m.ravel(),np.where(k,v,0).ravel(),H*(b-a)); c=np.bincount(m.ravel(),k.ravel(),H*(b-a)); return np.where(c>20,q/np.maximum(c,1),np.nan).reshape(H,b-a).astype("f4")
W=(c1-c0)//2*2; c1=c0+W; P=np.concatenate([nodes(a,min(a+1000,c1)) for a in range(c0,c1,1000)],1); X=np.array(Z[:H:2,c0:c1:2])*2-.5; X[(np.array(G0[:H:2,c0:c1:2])<1)]=np.nan
yx=np.stack([np.interp(X[...,0],CL[:,0],CL[:,k]) for k in (1,2)],-1); th=np.arctan2(X[...,1]-yx[...,0],X[...,2]-yx[...,1]); q=np.nanmedian(np.where(np.isfinite(th),np.exp(1j*th).real,np.nan),0)+1j*np.nanmedian(np.where(np.isfinite(th),np.exp(1j*th).imag,np.nan),0); ok=np.isfinite(q); u=np.full(len(q),np.nan); u[ok]=np.unwrap(np.angle(q[ok]))/2/np.pi; u=np.interp(np.arange(len(u)),np.flatnonzero(ok),u[ok]); sg=np.sign(u[-1]-u[0]); u=(u-u[0])*sg; print("turns from",c0,"to",c1,": %.2f"%u[-1],"turn length in columns at the ends: %.0f, %.0f"%(2/np.median(np.diff(u[:400])),2/np.median(np.diff(u[-400:]))))
def hp(p):
    k=np.isfinite(p); q=np.where(k,p,0); g=6/n/2.355; m=ndi.gaussian_filter(q,g)/np.maximum(ndi.gaussian_filter(k.astype("f4"),g),1e-3); return np.where(k,ndi.gaussian_filter(np.where(k,p-m,0),1.5),0),k
T,K=hp(P); M=(np.nan_to_num(P)>.5); L,c=ndi.label(M,np.ones((3,3))); ar=np.bincount(L.ravel())*n*n; big=np.isin(L,np.flatnonzero(ar>=.15)[1:] if ar[0]>=.15 else np.flatnonzero(ar>=.15)); G=np.random.default_rng(int(N))
t=0.
while t+2<=u[-1]+.35:
    i0,i1=np.searchsorted(u,[t,t+1]); j0,j1=np.searchsorted(u,[t+.4,t+2.6]); A=X[:,i0:i1]; B=X[:,j0:j1]; ka,kb=np.isfinite(A[...,0]),np.isfinite(B[...,0]); 
    if i1-i0<50 or not ka.any() or not kb.any(): t+=1; continue
    pb=np.argwhere(kb); tr=cKDTree(B[kb]); pa=np.argwhere(ka); dd,ii=tr.query(A[ka],k=12,distance_upper_bound=4500/um,workers=4); jj=np.minimum(ii,len(pb)-1); du=np.where(np.isfinite(dd),u[np.minimum(pb[jj][...,1]+j0,len(u)-1)]-u[pa[:,1]+i0][:,None],-9); good=(du>.4)&(du<1.6); one=good.any(1); j=good.argmax(1); r=pb[jj[np.arange(len(j)),j]]
    ry=np.full(A.shape[:2],np.nan,"f4"); rx=ry.copy(); ry[ka]=np.where(one,r[:,0]*2.,np.nan); rx[ka]=np.where(one,(r[:,1]+j0)*2.,np.nan); dist=np.nanmedian(np.where(one,dd[np.arange(len(j)),j],np.nan)); m=np.isfinite(ry); t0=T[::2,i0*2:i1*2:2]; k0=K[::2,i0*2:i1*2:2]; b0=big[::2,i0*2:i1*2:2]; l0=L[::2,i0*2:i1*2:2]
    def at(dy,dx,far=0): y=np.nan_to_num(ry)+dy; y=(y+far)%H if far else y; x=np.nan_to_num(rx)+dx; ok=m&k0&(y>=0)&(y<H-1)&(x>=0)&(x<W-1); yy,xx=np.clip(y,0,H-1).astype(int),np.clip(x,0,W-1).astype(int); return ok&K[yy,xx],yy,xx
    def cor(dy,dx,far=0):
        ok,yy,xx=at(dy,dx,far)
        if ok.sum()<3000: return np.nan
        a,b=t0[ok],T[yy,xx][ok]; a=a-a.mean(); b=b-b.mean(); return float((a*b).sum()/np.sqrt((a*a).sum()*(b*b).sum()+1e-9))
    def cover(far=0):
        ok,yy,xx=at(0,0,far); q=b0&ok; 
        if not q.any(): return np.nan,0
        o=ndi.binary_dilation(M,iterations=1)[yy,xx]; tot=np.bincount(l0[q],minlength=c+1); co=np.bincount(l0[q&o],minlength=c+1); e=tot>=8; return float((co[e]>.5*tot[e]).mean()) if e.any() else np.nan,int(e.sum())
    okn=at(0,0)[0].sum(); st=int(round(.42/n)); R=range(-7*st,7*st+1,st); S=[(a,b) for a in R for b in R]; v=[cor(*z) for z in S]
    if okn<3000: print(f"turn {t:.0f}: columns {c0+2*i0}-{c0+2*i1}: too little read on both ({okn} points)"); t+=1; continue
    b=int(np.nanargmax(v)); F=G.integers(int(12/n),int(60/n),40); far=[np.nanmax([cor(*z,far=int(f)) for z in S[::2]] or [np.nan]) for f in F]; cv=cover(); cf=[cover(int(f))[0] for f in F]
    print(f"turn {t:.0f}: columns {c0+2*i0}-{c0+2*i1}: next turn {dist*um*1e-3:.2f} mm off, {okn*4*n*n/100:.1f} cm2 on both; r at no shift {cor(0,0):.3f}, highest {v[b]:.3f} at {S[b][0]*n:+.1f}/{S[b][1]*n:+.1f} mm; by chance median {np.nanmedian(far):.3f}, largest of 40 {np.nanmax(far):.3f} | strokes {cv[1]}, half covered {cv[0]:.3f}, by chance {np.nanmean(cf):.3f} (highest {np.nanmax(cf):.3f})",flush=True); t+=1
