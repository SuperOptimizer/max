"""toppic.py UNROLL.map ROW0:ROW1 COL0:COL1 OUT.npz: a piece of an unwrapped strip (nodes of 8 voxels) as points, a pixel every 2 voxels, for a picture of what a net says there (topread.sh reads it, topscore.py read takes the answers; shape: the picture's); only followed ground (grade 2 and 3). No target in it"""
import sys,json,numpy as np,numcodecs.zstd as Z
F,a,b,OUT=sys.argv[1:5]; r0,r1=map(int,a.split(":")); c0,c1=map(int,b.split(":")); f=open(F,"rb"); J=json.loads(f.readline()); h,w,B=J["h"],J["w"],J["block"]; X=np.full((h,c1-c0+1,3),np.nan,"f4"); g=None
for i,n in enumerate(J["xyz"]):
    d=f.read(n)
    if (i+1)*B<=c0 or i*B>c1: continue
    q=np.frombuffer(Z.decompress(d),"u1").reshape(4,-1).T.copy().view("<i4").reshape(h,-1,3); q=np.cumsum(np.cumsum(q,0,dtype="i4"),1,dtype="i4"); v=np.where((q!=0).any(2,keepdims=True),q/J["scale"],np.nan)*2-.5; s,e=max(c0,i*B),min(c1+1,i*B+v.shape[1]); X[:,s-c0:e-c0]=v[:,s-i*B:e-i*B]
for e,n in J["maps"].items():
    if e=="g": g=np.frombuffer(Z.decompress(f.read(n)),"u1").reshape(h,w)[:,c0:c1+1]
    else: f.seek(n,1)
X=X[r0:r1+1].astype(float); g=g[r0:r1+1]; H,W=X.shape[0]-1,X.shape[1]-1; y,x=np.meshgrid((np.arange(H*4)+.5)/4,(np.arange(W*4)+.5)/4,indexing="ij"); i,j=y.astype(int),x.astype(int); u,v=(y-i)[...,None],(x-j)[...,None]
P=X[i,j]*(1-u)*(1-v)+X[i+1,j]*u*(1-v)+X[i,j+1]*(1-u)*v+X[i+1,j+1]*u*v; du=X[i+1,j]-X[i,j]; dv=X[i,j+1]-X[i,j]; n=np.cross(dv,du); n/=np.linalg.norm(n,axis=-1,keepdims=True)+1e-9
ok=np.isfinite(P).all(-1)&np.isfinite(n).all(-1)&(g[i,j]>=2)&(g[i+1,j]>=2)&(g[i,j+1]>=2)&(g[i+1,j+1]>=2); P,n=P[ok],n[ok]; k=np.flatnonzero(ok.ravel()); C=np.unique(np.concatenate([np.floor((P+d*n)/192).astype(int) for d in (-5,0,5)]),axis=0); np.savetxt(OUT[:-4]+".lst",C,"%d")
np.savez_compressed(OUT,P=P.astype("f4"),n=n.astype("f4"),t=np.ones(len(P),"u1"),turn=np.zeros(len(P),"u1"),rc=np.stack([y[ok]+r0,x[ok]+c0],1).astype("f4"),new=np.zeros(len(P),bool),at=k,shape=np.array(ok.shape)); print(ok.shape,"pixels, %.2f there,"%ok.mean(),len(C),"blocks; z",P[:,0].min().round(),"to",P[:,0].max().round())
