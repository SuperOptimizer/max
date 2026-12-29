"""falseink.py NAME ..: where does a net mark ink that is none? (28 December: is the ground the readers call unsure to blame?)
1. PHerc0306B and 0343, never taught: the strips' points (top/c306.npz, c343.npz), what the readers' mean says there (stretched as in training: .276 to 0, .760 to 1), against the net's answers (top/cNNN-NAME.npy): share over .5 by the readers' band, and out of which band all marks over .5 under the readers' .5 come. The readers are no truth, but it is their unsure ground that the dense labels taught
2. Paris 4's held-out boxes, native labels (p4f.py's points: largest answer within 2 voxels of the face): of the blank points the net marks over .5: how far the next labelled ink lies (voxels of 9.6 um), what the first net named says there, at which depth along the normal the mark is strongest; and the share over .5 at every depth from -10 to 10 voxels at blank points 10 voxels and more from any labelled ink"""
import sys,os,numpy as np; sys.path[:0]=["/root/ph/tools"]
N=sys.argv[1:]; B=np.array([-1,.001,.1,.2,.3,.5,.7,1.01]); nm="0 |  to .1 | .1-.2 | .2-.3 | .3-.5 | .5-.7 | over .7"
for j,s in (("c306","PHerc0306B"),("c343","PHerc0343")):
    t=np.load(f"/root/arm/top/{j}.npz")["t"]; y=np.clip(((t-1.)/254-.276)/.484,0,1); b=np.digitize(y,B)-1; n=np.bincount(b,minlength=7); print(f"FALSEINK {s}: {len(t)} points; readers' stretched mean {nm}; their share %: "+" ".join("%.1f"%(100*v/len(t)) for v in n))
    for a in N:
        f=f"/root/arm/top/{j}-{a}.npy"
        if not os.path.exists(f): continue
        v=np.load(f); v=v if v.ndim==1 else v.max(1); m=v>127 if v.dtype==np.uint8 else v>.5; k=np.bincount(b[m],minlength=7); print("   %-6s share over .5 in each band, %%: "%a+" ".join("%5.1f"%(100*x/max(y_,1)) for x,y_ in zip(k,n))+" ; of its marks under the readers' .5: "+" ".join("%2.0f"%(100*x/max(k[:5].sum(),1)) for x in k[:5])+" %% ; these marks are %.2f %% of all points"%(100*k[:5].sum()/len(t)))
from p4h import *
from scipy.spatial import cKDTree
O={l.split("\t")[0]:np.array(list(map(float,l.split("\t")[1:4]))) for l in open("/root/ph/data/p4h-boxes.tsv")}; T=np.arange(-10,10.01,.5); F=[surf(f"/root/p4h/b{k}/p4h-b{k}") for k in range(4)]; D={a:[] for a in N}; dist=[]; yy=np.concatenate([f[2] for f in F])
for k,(pos,nrm,ink) in enumerate(F):
    dist.append(cKDTree(pos[ink]).query(pos,workers=8)[0]*R); q=O[f"b{k}"]+pos*R; lo=np.maximum(np.floor(q.min(0)).astype(int)-14,0); hi=np.ceil(q.max(0)).astype(int)+14
    for a in N:
        v=read(f"/root/ph1/ev/{a}",*lo,*(hi-lo)).astype(np.float32); D[a].append(np.stack([tri(v,q-lo+t*R*nrm) for t in T],1))
dist=np.concatenate(dist); D={a:np.concatenate(v) for a,v in D.items()}; c=np.abs(T)<=2; bl=~yy; M={a:v[:,c].max(1) for a,v in D.items()}; S=M[N[0]]
q=[0,2,4,8,16,32,1e9]; h=np.histogram(dist[bl],q)[0]; print("FALSEINK Paris 4: %d ink, %d blank points; blank by distance to labelled ink, under 2, 4, 8, 16, 32 voxels of 9.6 um, over; share %%: "%(yy.sum(),bl.sum())+" ".join("%.0f"%(100*x/bl.sum()) for x in h))
for a in N:
    m=bl&(M[a]>127); r=np.histogram(dist[m],q)[0]; s=np.histogram(S[m]/255,[0,.05,.1,.2,.3,.5,1.01])[0]; print("   %-6s blank over .5 %.1f %%; by distance: "%(a,100*m.sum()/bl.sum())+" ".join("%5.1f"%(100*x/max(y_,1)) for x,y_ in zip(r,h))+" ; there %s says under .05, .1, .2, .3, .5, over: "%N[0]+" ".join("%2.0f"%(100*x/m.sum()) for x in s)+" %")
f=bl&(dist>=10); print("   share over .5 by depth along the normal, blank points 10 voxels and more from ink (%d); depth: "%f.sum()+" ".join("%5g"%t for t in T[::4]))
for a in N: print("   %-6s "%a+" ".join("%5.1f"%(100*(D[a][f,j]>127).mean()) for j in range(0,len(T),4)))
g=yy; print("   the same at ink points (%d)"%g.sum())
for a in N: print("   %-6s "%a+" ".join("%5.1f"%(100*(D[a][g,j]>127).mean()) for j in range(0,len(T),4)))
