"""tilesigns.py PRE.tsv: how many tiles of a vote (uw vote) are signed against the outward direction, and whether their neighbours are too"""
import sys,numpy as np
t=np.loadtxt(sys.argv[1]); p,sg,w,k,out=t[:,0].astype(int),t[:,2],t[:,4],t[:,5]>0,t[:,6]; g=t[:,7:10]; v=sg*out
print("tiles",len(t),"used %.3f"%k.mean(),"median outward %.3f"%np.median(v[k]))
if np.median(v[k])<0: v=-v
c=v<0; print("against the outward direction: all %.4f, used %.4f (%d); used and plainly (over .1) %.4f (%d)"%(c.mean(),c[k].mean(),(c&k).sum(),((v<-.1)&k).sum()/k.sum(),((v<-.1)&k).sum()))
u=np.unique(p); bad=0
from scipy.spatial import cKDTree
i=np.nonzero(k)[0]; T=cKDTree(g[i]); s=np.sign(v[i]); al=np.zeros(len(i),bool); fr=np.zeros(len(i))
for a,q in enumerate(T.query_ball_point(g[i],100,p=np.inf)): q=[b for b in q if b!=a]; fr[a]=np.mean(s[q]!=s[a]) if q else 0
d=v[i]<-.1; print("used, plainly inward: with over half of the used neighbours (within 200 voxels) outward %d of %d; in patches of their own kind %d"%((d&(fr>.5)).sum(),d.sum(),(d&(fr<=.5)).sum()))
B=(g[i]//320).astype(int); K,j=np.unique(B,axis=0,return_inverse=True); j=j.ravel(); n=np.bincount(j); m=np.bincount(j,v[i]<0)/n; o=n>=20; print("places of 640 voxels with 20 used tiles and over: %d; share of them with inward tiles over 5 %%: %.3f, over 20 %%: %.3f"%(o.sum(),(m[o]>.05).mean(),(m[o]>.2).mean()))
