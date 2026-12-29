"""dgap.py DIR NET ..: how far the net trails the 2D readers on hand labels, in standard deviations between ink and blank (d' = sqrt 2 times the normal quantile of the AUC: a step near 1 counts as much as one near .8), on ground it is taught on and on ground it is not: the fixed measure beside the clean judges since 28 December 2026. DIR/NET/h-SHEET.npz from ceilflat.py (HIST=)
Taught together: the sheets weighted as branch 187,500's errors had them, fixed. Errors by blocks of 512 voxels, 2,000 draws, the same for every net, so the differences to the first NET named are paired"""
import sys,os,numpy as np
from statistics import NormalDist
D,N=sys.argv[1],sys.argv[2:]; T={"p9b-s009":.07,"p9b-s010":.10,"p139-s012":.30,"p139-s006":.11,"p814-s031":.24,"p1447-s002":.23,"p1447-s003":.21}; G=np.linspace(1e-4,1-1e-4,20001); q=np.array([NormalDist().inv_cdf(x) for x in G])*2**.5
auc=lambda h: (lambda p,o: (p*(np.cumsum(o,-1)-o/2)).sum(-1)/np.maximum(p.sum(-1)*o.sum(-1),1))(h[...,0,:].astype(float),h[...,1,:].astype(float)); dp=lambda a: np.interp(a,G,q); R={}
for n in N:
    for f in sorted(os.listdir(f"{D}/{n}")):
        if not (f.startswith("h-") and f.endswith(".npz")): continue
        z=np.load(f"{D}/{n}/{f}"); s=f[2:-4]; nb=len(z["ours"]); g=np.random.default_rng(5); w=np.stack([np.bincount(g.integers(0,nb,nb),minlength=nb) for _ in range(2000)]).astype(float)
        v=[]
        for k in ("readers","ours"): h=z[k]; c=np.concatenate([h.sum(0)[None],np.tensordot(w,h,1)]); v.append(auc(c))
        R[n,s]=(v[0],v[1],dp(v[0])-dp(v[1]))
S=[s for s in dict.fromkeys(k[1] for k in R)]; new=[s for s in S if s not in T]; F=N[0]
def out(name,n,x,y): print(f"  {n:10s} {name:22s} {x}   gap in d' {y[0]:.2f} +- {np.nanstd(y[1:]):.2f}"+("" if n==F or zero(name) is None else f"   less {F} {y[0]-zero(name)[0]:+.3f} +- {np.nanstd((y-zero(name))[1:]):.3f}"))
Z={}; zero=lambda name: Z.get(name)
for n in N:
    for s in S:
        if (n,s) not in R: continue
        r,o,d=R[n,s]
        if n==F: Z[s]=d
        out(s,n,f"readers {r[0]:.3f}, ours {o[0]:.3f}",d)
    t=[s for s in T if (n,s) in R]
    if len(t)==len(T):
        w=np.array([T[s]**-2 for s in t]); d=sum(a*R[n,s][2] for a,s in zip(w,t))/w.sum()
        if n==F: Z["TAUGHT"]=d
        out("TAUGHT",n,"seven sheets together     ",d)
    if len(new)>1 and all((n,s) in R for s in new):
        d=np.mean([R[n,s][2] for s in new],0)
        if n==F: Z["NEVER TAUGHT"]=d
        out("NEVER TAUGHT",n,"sheets together, evenly   ",d)
