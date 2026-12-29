"""packgeo.py STRIP/geo OUT ZMAX: a strip's nodes for fill.py: known.zst (bits: on papyrus, below ZMAX voxels), x0..2.zst (the half-scale coordinate in quarters of a voxel, differences along the strip)"""
import sys,os,json,numpy as np,numcodecs
G,O,Z=sys.argv[1],sys.argv[2],float(sys.argv[3]); os.makedirs(O,exist_ok=True); X=np.load(G+"/s.xyz.npy",mmap_mode="r"); g=np.load(G+"/s.g.npy",mmap_mode="r"); H,L=g.shape; z=numcodecs.Zstd(9); S=4; K=np.asarray(g)>=2; f=np.asarray(X[...,0]); K&=np.isfinite(f)&(f*2<Z-20); open(O+"/known.zst","wb").write(z.encode(np.packbits(K).tobytes())); n=0
for i in range(3):
    q=np.rint(np.nan_to_num(np.asarray(X[...,i]))*S).astype("i4"); q[~K]=0; at=np.where(K,np.arange(L)[None],0); np.maximum.accumulate(at,1,out=at); q=np.take_along_axis(q,at,1); d=np.diff(q,axis=1,prepend=0)   # (unknown nodes repeat the last known one)
    assert abs(d).max()<32768; b=z.encode(d.astype("<i2").tobytes()); open(f"{O}/x{i}.zst","wb").write(b); n+=len(b)
json.dump(dict(shape=[H,L],steps=S),open(O+"/geo.json","w")); print(H,L,"known %.1fM"%(K.sum()/1e6),"%.0f MB"%(n/1e6))
