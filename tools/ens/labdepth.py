"""labdepth.py PTS.npz LABDIR: do a strip's labels lie where the strip lies, and how thick: how far its own unmarked points (cutpts.py's file, voxels of the labels) are from the nearest labelled voxel, in 24 chunks of four volumes drawn by lot"""
import sys,glob,os,numpy as np,numcodecs; from scipy.spatial import cKDTree; from scipy import ndimage as nd
z=np.load(sys.argv[1]); P=z["P"]; n=len(P); M=np.unpackbits(z["M"])[:n]>0; r=np.random.default_rng(1); Z=numcodecs.Zstd(5); V=sorted(glob.glob(sys.argv[2]+"/*-x[0-9]*[0-9].zarr")); H=np.zeros(20); HB=np.zeros(20); n0=0; W=[]
K=(P//128).astype(np.int64)@np.array([1<<24,1<<12,1]); o=np.argsort(K); K=K[o]
for v in [V[i] for i in r.permutation(len(V))[:4]]:
    F=[f for f in os.listdir(v) if f.count(".")==2 and f[0]!="."]; F=[F[i] for i in r.permutation(len(F))]; got=0
    for f in F:
        q=np.array([int(x) for x in f.split(".")]); k=int(q@np.array([1<<24,1<<12,1])); i=o[np.searchsorted(K,k):np.searchsorted(K,k+1)]; i=i[~M[i]]
        if len(i)<200: continue
        a=np.frombuffer(Z.decode(open(v+"/"+f,"rb").read()),"u1").reshape(128,128,128); s=(a>0)&(a!=2)
        if s.sum()<20000: continue
        p=(P[i]-q*128); d=nd.distance_transform_edt(~s); x=d[tuple(p.T)]; H+=np.histogram(x,np.r_[np.arange(20)*.75-.01,99])[0][:20]; n0+=len(x)
        din=nd.distance_transform_edt(s); W.append(np.percentile(din[s],95)*2); got+=1
        if got>=6: break
print(sys.argv[2],"unmarked points",n0,"distance to the nearest labelled voxel, steps of .75:",np.round(H/n0,3)[:12],"thickness (95th pct of twice the depth) %.1f"%np.mean(W))
