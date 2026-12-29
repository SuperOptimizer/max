"""rejudge.py LOOK.npz MEAN.npz PTS.npz ..: the readers' word at a judge's points, from their maps (MEAN: tea_J, rows_J as ptspic.py writes them, 0 not read) in place of what the label volumes hold there. PHerc0211's first judge took the volumes, a voxel to each side: on a third of its points they hold "blank by place" (off the written face), .14 to .18 of the readers' ink among them. LOOK.npz's t and the pictures' tea_J change, nothing else (where the maps have no word: .40, neither ink nor blank); the old LOOK.npz stays beside it as LOOK-vol.npz"""
import sys,os,numpy as np
L,M=sys.argv[1:3]; Z=dict(np.load(L)); m=np.load(M); q=np.rint(Z["rc"]*2-.5).astype(int); t=np.zeros(len(q),np.uint8)
for j in np.unique(Z["turn"]):
    k=np.flatnonzero(Z["turn"]==j); lo=np.rint(m[f"rows_{j}"]*2).astype(int); T=m[f"tea_{j}"]; a=q[k]-lo; ok=((a>=0)&(a<T.shape)).all(1); t[k[ok]]=T[tuple(a[ok].T)]
print("points",len(t),"without a word now %.4f"%(t==0).mean(),"changed by over .1: %.3f"%(abs(t.astype(int)-Z["t"])>25).mean()); t[t==0]=103; old=L[:-4]+"-vol.npz"; os.path.exists(old) or os.link(L,old)
Z["t"]=t; np.savez_compressed(L+".t.npz",**Z); os.replace(L+".t.npz",L)
for f in sys.argv[3:]:
    z=dict(np.load(f)); [z.__setitem__(n,np.where(z[n]>0,m[n],0).astype("u1")) for n in list(z) if n[:4]=="tea_"]; np.savez_compressed(f+".t.npz",**z); os.replace(f+".t.npz",f)
