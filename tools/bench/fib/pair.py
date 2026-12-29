"""pair.py BEFORE.f4 NAME=AFTER.f4 .. [ROWS=lo:hi,..]: the same rays before and after; errors from squares of 1 cm"""
import sys, os, numpy as np, tight as T
A=T.load(sys.argv[1]); key=lambda r:(r[:,0].astype("i8")*200000+r[:,1].astype("i8")); R=os.environ.get("ROWS")
ka=key(A); 
if R: s=[tuple(map(int,v.split(":"))) for v in R.split(",")]; q=np.zeros(len(A),bool); [q.__ior__((A[:,0]>=a)&(A[:,0]<b)) for a,b in s]; A=A[q]; ka=ka[q]
o=np.argsort(ka); A=A[o]; ka=ka[o]; fa=T.face(A[:,5:]); M=np.nanmedian(fa); sq=(A[:,0]//133).astype("i8")*2000+(A[:,1]//133).astype("i8"); _,sq=np.unique(sq,return_inverse=True); print("before: rays",len(A),"middle %.2f"%M)
def ratio(num,den,g):   # difference of two ratios with a bootstrap over the squares
    n=np.stack([np.bincount(sq,v.astype(float),minlength=sq.max()+1) for v in num]); d=np.stack([np.bincount(sq,v.astype(float),minlength=sq.max()+1) for v in den]); f=lambda w:(n@w)/(d@w); B=np.array([f(np.bincount(g.integers(0,n.shape[1],n.shape[1]),minlength=n.shape[1]).astype(float)) for _ in range(200)]); return f(np.ones(n.shape[1])),B.std(0),(B[:,1]-B[:,0]).std()
for a in sys.argv[2:]:
    nm,p=a.split("="); B=T.load(p); kb=key(B); o=np.argsort(kb); B=B[o]; kb=kb[o]; i=np.searchsorted(kb,ka).clip(0,len(kb)-1); hit=kb[i]==ka; fb=np.where(hit,T.face(B[i][:,5:]),np.nan); g=np.random.default_rng(1); y=[f"{nm:10s} middle {np.nanmedian(fb):.2f}"]
    for w,t in ((1,"within 1"),(2,"within 2"),(4,"within 4")):
        v,e,ed=ratio([abs(fa-M)<=w,abs(fb-M)<=w],[np.isfinite(fa),np.isfinite(fb)],g); y.append(f"{t} {v[0]:.3f} -> {v[1]:.3f} ({v[1]-v[0]:+.3f} +- {ed:.3f})")
    y.append(f"shown {np.isfinite(fa).mean():.3f} -> {np.isfinite(fb).mean():.3f}"); print(" | ".join(y))
    if "-v" in os.environ.get("OPT",""):
        for t,k in [(f"{m}-{m+1} m",(A[:,1]*.0000749//1)==m) for m in range(10)]+[(f"rows {a}-{b}",(A[:,0]>=a)&(A[:,0]<b)) for a,b in ((0,730),(730,1390),(1390,2050),(2050,2768))]:
            u,v=fa[k],fb[k]; print("   %-14s within 1: %.3f -> %.3f"%(t,(abs(u[np.isfinite(u)]-M)<=1).mean(),(abs(v[np.isfinite(v)]-M)<=1).mean()))
