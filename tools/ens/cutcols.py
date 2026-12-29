"""cutcols.py MAP LABDIR C0-C1 ..: the last word on held-out columns: every labelled voxel of LABDIR/*.zarr whose nearest node of the columns (3 more on each side, every node of grade 1 and more, also those at holes, whose normal the first cut could not take) lies within 9 voxels, no more than 6 along the sheet's smoothed normal, goes. DRY=1: only counts"""
import sys,os,glob,json,numpy as np,numcodecs; sys.path[:0]=["/root/r0211"]; from turnhold import ground; from scipy import ndimage as nd; from scipy.spatial import cKDTree; from concurrent.futures import ProcessPoolExecutor
F,LAB=sys.argv[1:3]; S=[tuple(map(int,s.split("-"))) for s in sys.argv[3:]]; X,g=ground(F); P=[];N=[]
for a,b in S:
    a-=3+8; b+=4+8; x=np.asarray(X[:,a:b],"f4"); G=(g[:,a:b]>=1)&np.isfinite(x[...,0]); w=nd.gaussian_filter(G.astype("f4"),1.5); s=np.stack([nd.gaussian_filter(np.where(G,x[...,i],0),1.5) for i in range(3)],-1)/np.maximum(w,1e-3)[...,None]; n=np.cross(np.gradient(s,axis=1),np.gradient(s,axis=0)); n/=np.maximum(np.linalg.norm(n,axis=-1,keepdims=True),1e-6); G[:,:8]=False; G[:,-8:]=False; P.append(x[G]); N.append(n[G])
P,N=np.concatenate(P),np.concatenate(N); T=cKDTree(P); C=np.unique((P//128).astype(int),axis=0); C=np.unique(np.concatenate([C+np.array(d)-1 for d in np.ndindex(3,3,3)]),axis=0); DRY="DRY" in os.environ
def one(f):
    k=np.array([int(v) for v in os.path.basename(f).split(".")])*128; Z=numcodecs.Zstd(5); a=np.frombuffer(Z.decode(open(f,"rb").read()),"u1").reshape(128,128,128).copy(); q=np.argwhere((a>0)&(a!=2)); d,i=T.query(q+k,distance_upper_bound=9); m=np.isfinite(d); m[m]=np.abs(((q[m]+k-P[i[m]])*N[i[m]]).sum(1))<=6
    if m.any() and not DRY: a[tuple(q[m].T)]=0; t=f+".t"; open(t,"wb").write(Z.encode(a.tobytes())); os.replace(t,f)
    return len(q),int(m.sum()),int((a[tuple(q[m].T)]>127).sum()) if DRY else 0
if __name__=="__main__":
    J=[f for V in sorted(glob.glob(LAB+"/*-x[0-9]*[0-9].zarr")) for f in (V+"/"+".".join(map(str,c)) for c in C) if os.path.exists(f)]
    with ProcessPoolExecutor(10) as e: R=np.array(list(e.map(one,J,chunksize=16)))
    print("CUT3 nodes",len(P),"files",len(J),"labelled voxels",R[:,0].sum(),"within reach",R[:,1].sum(),"ink",R[:,2].sum(),"(dry)" if DRY else "taken out")
