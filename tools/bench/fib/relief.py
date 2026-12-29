"""relief.py O CT [WINDOWS 12] [SEED 3]: is the fine relief of the written face woven like papyrus? The face found on every node by itself (no neighbour asked), what it does within .3 mm, its likeness to itself along the strip, along the height and aslant. O, CT as src/mend.c reads them; MEND: the program (./mend)"""
import sys,os,subprocess,numpy as np; sys.path[:0]=[os.path.dirname(os.path.abspath(__file__))]
from scipy import ndimage as ndi
from concurrent.futures import ProcessPoolExecutor
import tight as TI
O,CT=sys.argv[1:3]; K=int((sys.argv+["12"])[3]) if len(sys.argv)>3 else 12; SEED=int(sys.argv[4]) if len(sys.argv)>4 else 3; h,w=(int(v) for v in open(O+".txt").read().split()[:2]); S=200; G=4; OUT=O+".relief"; g=np.random.default_rng(SEED); X=np.memmap(O+".xyz.f4","f4","r",shape=(h,w,3)); Z=np.full((S,K*(S+G),3),np.nan,"f4"); i=0
while i<K:
    r,c=int(g.integers(0,h-S)),int(g.integers(0,w-S)); q=np.asarray(X[r:r+S,c:c+S])
    if np.isfinite(q[...,0]).mean()>.85: Z[:,i*(S+G):i*(S+G)+S]=q; i+=1
Z.tofile(OUT+".xyz.f4"); np.full(Z.shape[:2],3,"u1").tofile(OUT+".g.u8"); open(OUT+".txt","w").write("%d %d 0 0 4.0\n"%Z.shape[:2]); subprocess.run([os.environ.get("MEND","./mend"),"tight",OUT,CT,OUT+".f4","16","1","1"],check=True,env={"MEND_GB":"8",**os.environ},stdout=subprocess.DEVNULL)
t=TI.load(OUT+".f4"); f=np.concatenate(list(ProcessPoolExecutor(8).map(TI.face,np.array_split(t[:,5:],80)))); F=np.full(Z.shape[:2],np.nan); F[t[:,0].astype(int),t[:,1].astype(int)]=f; print("rays",len(t),"a face on",np.isfinite(f).mean().round(3))
L=[(1,0),(0,1),(1,1),(2,0),(0,2),(3,0),(0,3),(2,2),(4,0),(0,4),(3,3),(6,0),(0,6),(4,4),(10,0),(0,10),(7,7)]; R=[]
for i in range(K):
    a=F[:,i*(S+G):i*(S+G)+S]; m=np.isfinite(a); med=ndi.median_filter(np.where(m,a,np.nanmedian(a)),9); m&=abs(a-med)<4; G4=lambda v: ndi.gaussian_filter(v,4); e=np.where(m,a,0); e=np.where(m,e-G4(e)/np.maximum(G4(m*1.),1e-3),0); m&=G4(m*1.)>.3; e=np.clip(e,-3,3)*m; c=[]
    for l in L:
        for s in ((l[0],l[1]),(l[0],-l[1])):
            b=np.roll(e,s,(0,1)); k=m&np.roll(m,s,(0,1)); c.append((e*b)[k].mean()/(e*e)[m].mean())
    R.append(np.array(c).reshape(-1,2).mean(1).tolist()+[np.sqrt((e*e)[m].mean()),m.mean()])
R=np.array(R); print("rms %.2f voxels, on %.2f of the nodes"%tuple(R[:,-2:].mean(0)))
for l,a,b in zip(L,R.mean(0),R.std(0)/K**.5): print("%2d up, %2d along (%.1f nodes): %+.3f +-%.3f"%(l[0],l[1],np.hypot(*l),a,b))
[os.remove(OUT+x) for x in(".xyz.f4",".g.u8",".txt",".f4")]
