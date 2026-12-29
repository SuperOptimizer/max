"""tight.py NAME=RAYS.f4 ..: how far a strip lies from its written face, on rays by lot (mend tight). In front (minus) is the core's side."""
import sys, numpy as np
LOW=float(__import__("os").environ.get("LOW","62")); Z=np.arange(-32,33)*.5
def face(g):
    """per ray the face nearest to the surface: 3 voxels of air (mean under LOW) in front, 4 of papyrus behind (25 greys over it at least), the place of half the fall between them; nan: none within 12"""
    c=np.concatenate([np.zeros((len(g),1)),np.cumsum(g,1)],1); n=g.shape[1]; best=np.full(len(g),np.nan)
    for i in range(8,n-9):
        if abs(Z[i])>12.5: continue
        a=(c[:,i-1]-c[:,i-7])/6 if i>=7 else None; b=(c[:,i+10 if i+10<=n else n]-c[:,i+2])/(min(i+10,n)-i-2); h=(a+b)/2
        ok=(a<LOW)&(b-a>25)&(g[:,i]<h)&(g[:,i+1]>=h)&(g[:,i-6:i]>0).all(1); t=Z[i]+.5*(h-g[:,i])/np.maximum(g[:,i+1]-g[:,i],1e-6); k=ok&(np.isnan(best)|(abs(t)<abs(best))); best=np.where(k,t,best)
    return best
def load(f): r=np.fromfile(f,"<f4").reshape(-1,70); return r
def stat(f,mid=None):
    k=np.isfinite(f); d=f[k]; m=np.median(d) if mid is None else mid; return dict(rays=len(f),shown=k.mean(),middle=np.median(d),within1=(abs(d-m)<=1).mean(),within2=(abs(d-m)<=2).mean(),over4=(abs(d-m)>4).mean(),err=((abs(d-m)<=1).mean()*(1-(abs(d-m)<=1).mean())/k.sum())**.5)
if __name__=="__main__":
    for a in sys.argv[1:]:
        n,p=a.split("="); r=load(p); f=face(r[:,5:]); print(n," ".join(f"{k} {v:.3f}" if isinstance(v,float) else f"{k} {v}" for k,v in stat(f).items()))
