"""holdrest.py STRIPS HOLD.boxes COL0-COL1 OUT.boxes: what HOLD.boxes leaves open of its own turn. STRIPS: the unwrap's strip-NNN folders (6,675 columns each, counted from the outer end; the map's columns count from the core: column c lies at 284,096 - c). COL0-COL1: the turn's columns of the map. Writes every cell of 256 voxels of level 0 within 48 voxels (.11 mm, as far as a label reaches from the sheet) of any node of the turn, trusted or not, that HOLD.boxes does not hold, in its form"""
import sys,numpy as np,tifffile
S,H,C,O=sys.argv[1:]; a,b=[284096-int(v) for v in C.split("-")][::-1]; w=np.loadtxt(H,dtype=np.int64,usecols=range(6)); L=next(l for l in open(H) if l.strip() and l[0]!="#").split()
key=lambda c:(c[...,0]<<40)|(c[...,1]<<20)|c[...,2]
assert (w[:,3:]-w[:,:3]==256).all() and (w[:,:3]%256==0).all(); have=np.unique(key(w[:,:3]//256)); K=[]; n=m=0
for s in range(a//6675,b//6675+1):
    q=np.stack([tifffile.imread(f"{S}/strip-{s:03d}/{k}.tif")[:,max(a-s*6675,0):b+1-s*6675] for k in "zyx"],-1); q=q[(q>0).all(-1)]; k=key(q.astype(np.int64)//256); n+=len(k); m+=int(np.isin(k,have).sum())
    for d in np.stack(np.meshgrid(*[(-48,0,48)]*3),-1).reshape(-1,3): K.append(np.unique(key(np.maximum(q+d,0).astype(np.int64)//256)))
k=np.setdiff1d(np.unique(np.concatenate(K)),have); c=np.stack([k>>40,(k>>20)&0xfffff,k&0xfffff],-1)*256
open(O,"w").writelines("%d %d %d %d %d %d %s\n"%(*p,*(p+256)," ".join(L[6:])) for p in c); print(f"{O}: {n} nodes, {m/n:.4f} of them in the {len(w)} boxes; {len(c)} more boxes")
