"""lookbands.py DIR NAME=FILE:KEY ..: how fine a net agrees with the readers, on the held-out stretches of a look: correlation of its map with the readers' mean by the size of the marks (differences of Gaussians), PHerc0211 (columns 4, 8) and 1447 (11, 39). FILE: the ending of ptsSCROLL-FILE.npz (ptspic.py).
Under each net after the first: its difference from the first, with an error by places of 3 mm drawn again (the same places for both); at the end both scrolls' mean of the difference"""
import sys,numpy as np; from scipy import ndimage as nd
D=sys.argv[1]+"/"; S=[.05,.1,.2,.4,.8,1.6]; f=lambda v: np.where(v>0,(v.astype("f4")-1)/254,np.nan); R=np.random.default_rng(0); W=[]
def g(v,s): e=np.isfinite(v); w=nd.gaussian_filter(e.astype("f4"),s); return np.where(e,nd.gaussian_filter(np.where(e,v,0),s)/np.maximum(w,1e-3),np.nan)
def cor(m): n,x,y,xx,yy,xy=np.moveaxis(m,-1,0); return (xy/n-x*y/n**2)/np.sqrt((xx/n-(x/n)**2)*(yy/n-(y/n)**2))
for sc,px in (("0211",37.45e-3),("1447",34.56e-3)):
    T=np.load(D+f"pts{sc}-start.npz"); X=[f(T[f"tea_{j}"]) for j in (0,1)]; print("PHerc"+sc,"%.1f cm2"%(sum(np.isfinite(x).sum() for x in X)*(px/10)**2),"      all        "+"      ".join(f"{a}-{b}" for a,b in zip(S,S[1:])),"mm"); first=None; Z=[np.load(D+f"pts{sc}-{a.split('=')[1].split(':')[0]}.npz")[a.split(":")[1]+f"_{j}"] for a in sys.argv[2:] for j in (0,1)]
    E=[np.isfinite(X[j])&np.all([Z[i]>0 for i in range(j,len(Z),2)],0) for j in (0,1)]; w=round(3/px); A=[[g(np.where(e,x,np.nan),q/px) for q in S] for x,e in zip(X,E)]   # (the ground that all of them have)
    for i,a in enumerate(sys.argv[2:]):
        M=[]
        for j in (0,1):
            e=E[j]; y=np.where(e,f(Z[2*i+j]),np.nan); B=[g(y,q/px) for q in S]; I=np.nonzero(e); pl=(I[0]//w)*1000+I[1]//w; _,pl=np.unique(pl,return_inverse=True); n=pl.max()+1
            pair=[(X[j][e],y[e])]+[((A[j][k]-A[j][k+1])[e],(B[k]-B[k+1])[e]) for k in range(5)]; M.append(np.stack([np.stack([np.bincount(pl,c.astype("f8"),n) for c in (np.ones(len(u)),u,v,u*u,v*v,u*v)],-1) for u,v in pair],1))
        M=np.concatenate(M); r=cor(M.sum(0)); print("%-24s"%a.split("=")[0]," ".join("%6.3f      "%q for q in r))
        if first is None: first=M,r; dr=[np.bincount(R.integers(0,len(M),len(M)),minlength=len(M)) for _ in range(400)]; continue
        b=np.array([cor(np.tensordot(q,M,(0,0)))-cor(np.tensordot(q,first[0],(0,0))) for q in dr]); print("%-24s"%"   less the first"," ".join("%+.3f+-%.3f"%x for x in zip(r-first[1],b.std(0)))); W.append((i,r-first[1],b.std(0)))
for i in sorted({x[0] for x in W}): d=[x for x in W if x[0]==i]; print("%-24s"%(sys.argv[2+i].split("=")[0]+", both scrolls")[:40]," ".join("%+.3f+-%.3f"%x for x in zip(np.mean([x[1] for x in d],0),np.sqrt(sum(x[2]**2 for x in d))/len(d))))
