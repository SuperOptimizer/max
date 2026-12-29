"""neigh.py: our nets' ink 4 to 7 layers off a sheet that all teachers call blank: is it a neighbouring sheet's ink? Only where another inked sheet of the same window passes within 1.5 layers of the spot"""
import glob,os,numpy as np
from scipy.spatial import cKDTree
W={}
for l in open("windows.tsv"): f=l.rstrip().split("\t"); W[f"{f[1]}.{f[0]}"]=float(f[3])
q=lambda a,b:a/b if b>0 else float("nan")
for n in ("n24","n96"):
    T=np.zeros((2,2,5))   # near side/far side of the sheet (towards the written face or away), marked or not: area, near another sheet, that sheet's teachers sure blank, sure ink, mean of theirs
    for f in sorted(glob.glob("deep/*.npz")):
        k=os.path.basename(f)
        if k.rsplit(".",2)[1][0]!="R": continue
        z=np.load("pts/"+k); d=np.load(f)
        if n not in d.files or len(np.unique(z["sheet"]))<2: continue
        um=W[k[:-4]]; us=4*um if um<4 else um; tb=(z['v3']<.28)&(z['v4']<.28)&(z['st']<.21); ti=(z['v3']>.70)&(z['v4']>.57)&(z['st']>.85); mean=(z['v3']+z['v4']+z['st'])/3; P,N,sh=z["pos"].astype(float),d["normal"],z["sheet"]; a=z["mm"].astype(float)**2
        for s in np.unique(sh):
            o=np.flatnonzero(sh!=s); t=cKDTree(P[o]); m=np.flatnonzero((sh==s)&tb)
            if not len(m): continue
            for dd in (-7,-6,-5,-4,4,5,6,7):
                e,i=t.query(P[m]+N[m]*dd*9.6/us,distance_upper_bound=1.5*9.36/us); hit=np.isfinite(e); j=o[np.where(hit,i,0)]; ink=d[n][dd+7,m]>=128
                for g in (0,1):
                    u=ink==bool(g); x=u&hit; T[int(dd>0),g]+=[a[m][u].sum()/4,a[m][x].sum()/4,a[m][x&tb[j]].sum()/4,a[m][x&ti[j]].sum()/4,(a[m]*mean[j])[x].sum()/4]
    print(n)
    for side in (0,1):
        for g in (1,0): t=T[side,g]; print(f"  {'towards the written face' if side else 'away from it'}, 4 to 7 layers, we say {'ink' if g else 'blank'}: {t[0]:.1f} mm2, another inked sheet there: {q(t[1],t[0]):.3f}; its teachers sure blank {q(t[2],t[1]):.3f}, sure ink {q(t[3],t[1]):.3f}, mean {q(t[4],t[1]):.3f}")
