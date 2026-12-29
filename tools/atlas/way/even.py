"""even.py SRC OUT: loose sheets side by side (SRC.xyz.f4 .g.u8 .txt), each stretched by one number a direction so that its nodes stand 8 voxels apart in the middle; 120 empty columns between. OUT.back.npy: for every new node the old row and column (-1 none)"""
import sys,numpy as np; from scipy import ndimage as ndi
S,O=sys.argv[1:3]; h,w=map(int,open(S+".txt").read().split()[:2]); X=np.fromfile(S+".xyz.f4","<f4").reshape(h,w,3); G=np.fromfile(S+".g.u8","u1").reshape(h,w); k=np.isfinite(X[...,0]); e=ndi.binary_closing(np.pad(k.any(0),20),np.ones(17))[20:-20]; R=np.flatnonzero(np.diff(np.r_[0,e.astype(int),0])).reshape(-1,2); T=[]
for a,b in R:
    x=X[:,a:b]*2; g=G[:,a:b]; ok=g>1; ok=ok if ok.sum()>50 else g>0
    dc=np.linalg.norm(np.diff(x,axis=1),axis=2)[ok[:,1:]&ok[:,:-1]]; dr=np.linalg.norm(np.diff(x,axis=0),axis=2)[ok[1:]&ok[:-1]]; sc,sr=np.nanmedian(dc)/8,np.nanmedian(dr)/8
    H,W=int(h*sr),int((b-a)*sc); r,c=np.mgrid[:H,:W]; r=r/sr; c=c/sc; f=np.isfinite(x[...,0]); y=np.stack([ndi.map_coordinates(np.where(f,x[...,i],0),(r,c),order=1) for i in range(3)],-1); q=ndi.map_coordinates(f.astype("f4"),(r,c),order=1); y[q<.999]=np.nan; n=g[np.minimum(np.rint(r),h-1).astype(int),np.minimum(np.rint(c),b-a-1).astype(int)]*(q>=.999); T.append((y/2,n,r,c+a,sc,sr))
H=max(t[0].shape[0] for t in T); W=sum(t[0].shape[1]+120 for t in T)-120; x=np.full((H,W,3),np.nan,"f4"); g=np.zeros((H,W),"u1"); B=np.full((H,W,2),-1,"f4"); at=0
for y,n,r,c,sc,sr in T: H1,W1=n.shape; x[:H1,at:at+W1]=y; g[:H1,at:at+W1]=n; v=np.isfinite(y[...,0]); B[:H1,at:at+W1]=np.where(v[...,None],np.stack([r,c],-1),-1); at+=W1+120
x.tofile(O+".xyz.f4"); g.tofile(O+".g.u8"); open(O+".txt","w").write(f"{H} {W}\n"); np.save(O+".back.npy",B.astype("f4")); print(len(T),"sheets; stretch along columns",np.round([t[4] for t in T],2),"rows",np.round([t[5] for t in T],2),"grid",H,W,"grade 3 nodes",(G>1).sum(),"->",(g>1).sum())
