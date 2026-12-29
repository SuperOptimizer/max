"""edgedist.py PIXELS.npz ..: does the net answer worse near the rim of what it sees? ceilflat.py's SAVE= files (maps of infer: each chunk of 192^3 scan voxels comes from ONE window of 256^3 cells of 9.6 um centred on it): the pixels by their distance to the chunk's middle (largest of the three axes, in thirds of the pixels), the net's score and the readers' on the same pixels, as d'. Ground of every ring is other ground, so the readers' column is the measure of how hard it is: read the gap. Errors by blocks of 512 voxels, 1,000 draws. T=chunk, reads no scan"""
import sys,os,numpy as np
from statistics import NormalDist
T=int(os.environ.get("T","192")); G=np.linspace(1e-4,1-1e-4,20001); Q=np.array([NormalDist().inv_cdf(x) for x in G])*2**.5; dp=lambda a: np.interp(a,G,Q)
def auc(p,q): p,q=p.astype(float),q.astype(float); return (p*(np.cumsum(q,-1)-q/2)).sum(-1)/np.maximum(p.sum(-1)*q.sum(-1),1)
A=[[],[],[]]
for f in sys.argv[1:]:
    z=np.load(f); t=z["ink"]; b=z["block"]; o=z["ours"]; r=max((z["readers"],z["readersr"]),key=lambda v: auc(*[np.bincount(np.clip(v[t==j]*4,0,1023).astype(int),minlength=1024) for j in (True,False)])); p=np.floor(z["at"]+.5)
    d=np.abs((p%T)-(T-1)/2).max(1); nb=b.max()+1; w=np.stack([np.bincount(np.random.default_rng(s).integers(0,nb,nb),minlength=nb) for s in range(1000)]); q=np.quantile(d,[1/3,2/3]); L=[]
    for k,m in enumerate((d<=q[0],(d>q[0])&(d<=q[1]),d>q[1])):
        X=[]
        for v in (r,o): c=np.clip(v*4,0,1023).astype(int); h=[np.bincount(b[m&(t==j)]*1024+c[m&(t==j)],minlength=nb*1024).reshape(nb,1024) for j in (True,False)]; X.append((auc(h[0].sum(0),h[1].sum(0)),auc(w@h[0],w@h[1])))
        g=dp(X[0][0])-dp(X[1][0]); e=np.nanstd(dp(X[0][1])-dp(X[1][1])); L.append(f"{X[0][0]:.3f} {X[1][0]:.3f} gap {g:.2f}+-{e:.2f}"); A[k].append((g,e))
    print(f"{os.path.basename(f):18s} middle (to {q[0]:.0f} voxels): {L[0]} | {L[1]} | outer (from {q[1]:.0f}): {L[2]}")
print("together, weighted:"," | ".join("%.2f +- %.2f"%(sum(g/e**2 for g,e in a)/sum(e**-2 for _,e in a),sum(e**-2 for _,e in a)**-.5) for a in A))
