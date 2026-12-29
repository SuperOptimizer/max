"""fromboxes.py GLOB C0 C1 OUT.npz: a strip's own places (z y x, voxels of the scan) on columns C0..C1 (nodes), from its public box files, where the big map is no longer on the disk; grade too"""
import sys,json,glob,numpy as np
F=sorted(glob.glob(sys.argv[1])); c0,c1=int(sys.argv[2]),int(sys.argv[3]); X=None; N=92
for f in F:
    z=np.load(f,allow_pickle=False); I=z["rows"]; J=json.loads(z["strip"].tobytes()); h,w=J["h"],J["w"]; n=len(I); c=I%1000000; k=np.flatnonzero((c+N>c0)&(c<c1))
    if X is None: X=np.full((h,c1-c0,3),np.nan,"f4"); G=np.zeros((h,c1-c0),"u1")
    if not len(k): continue
    q=np.cumsum(np.ascontiguousarray(z["x"].T).reshape(-1).view("<i4").reshape(n,N,N,3),axis=2,dtype="i4"); g=z["g"]; bad=q[...,0]==-(1<<30)
    for j in k:
        r=int(I[j])//1000000; a,b=max(c0,int(c[j])),min(c1,int(c[j])+N); s=np.s_[:,a-int(c[j]):b-int(c[j])]; v=q[j][s]/256.*2-.5; v[bad[j][s]]=np.nan; t=np.s_[r:r+N,a-c0:b-c0]; o=np.isfinite(v[...,0]); X[t][o]=v[o]; G[t]=np.maximum(G[t],g[j][s])
print(X.shape,np.isfinite(X[...,0]).mean()); np.savez(sys.argv[4],x=X,g=G,c0=c0)
