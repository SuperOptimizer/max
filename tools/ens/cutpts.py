"""cutpts.py POINTS.npz LABDIR: the dark patches and the held-out columns go from a strip's label volumes, by the strip's own points (POINTS: P, voxels of the scan, 8 apart, every read node near a marked one; M marked; H in a held-out column). Every voxel goes with its nearest point (the next turn lies 12 to 16 voxels off): if that one is marked and nearer than 9 voxels, the voxel becomes unknown, blank by place too; so does whatever lies within 6 voxels of a held-out column's point. DRY=1: only counts what is left
cutpts.py make POINTS_OF_THE_STRIP.npz OUT.npz C0-C1 ..: that file from the strip's points (zyx, rc, dark): held out are the columns C0-C1, all rows, 3 nodes more on each side"""
import sys,os,glob,numpy as np
if sys.argv[1]=="make":
    z=np.load(sys.argv[2]); c=z["rc"][:,1]; H=np.zeros(len(c),bool)
    for s in sys.argv[4:]: a,b=map(int,s.split("-")); H|=(c>=a-3)&(c<=b+3)
    del c; M=H|(z["dark"]>0); P=z["zyx"]; C=(P>>4).astype(np.int16); G=np.zeros(C.max(0)+3,bool); q=np.unique(C[M].astype(np.int64)@np.array([1<<32,1<<16,1])); q=np.stack([q>>32,(q>>16)&65535,q&65535],1)
    for d in np.ndindex(3,3,3): G[tuple((q+np.array(d)).T)]=True
    k=G[tuple((C+1).T)]; np.savez_compressed(sys.argv[3],P=P[k],M=np.packbits(M[k]),H=np.packbits(H[k])); print("points",len(P),"marked %.4f, held out %.4f"%(M.mean(),H.mean()),"kept",int(k.sum())); sys.exit()
import numcodecs; from scipy.spatial import cKDTree; from scipy import ndimage as nd; from concurrent.futures import ProcessPoolExecutor
z=np.load(sys.argv[1]); P=z["P"]; M=np.unpackbits(z["M"])[:len(P)]>0; H=np.unpackbits(z["H"])[:len(P)]>0; key=lambda c: (c[...,0].astype(np.int64)*4096+c[...,1])*4096+c[...,2]; K=key(P//128); o=np.argsort(K,kind="stable"); P,H,M,K=P[o],H[o],M[o],K[o]; U,S=np.unique(K,return_index=True); E=np.r_[S[1:],len(K)]; AT=dict(zip(U.tolist(),zip(S.tolist(),E.tolist()))); DRY="DRY" in os.environ
W=np.unique(P[M]//128,axis=0); W=np.unique(np.concatenate([W+np.array(d)-1 for d in np.ndindex(3,3,3)]),axis=0)
def one(f):
    k=np.array([int(v) for v in os.path.basename(f).split(".")]); I=[AT[q] for d in np.ndindex(3,3,3) if (q:=int(key(k+np.array(d)-1))) in AT]
    if not I: return 0,0,0,0
    I=np.concatenate([np.arange(*i) for i in I]); p=P[I].astype("f4")-k*128; I=I[((p>-14)&(p<142)).all(1)]
    if not M[I].any(): return 0,0,0,0
    p=P[I].astype("f4")-k*128; Z=numcodecs.Zstd(5); a=np.frombuffer(Z.decode(open(f,"rb").read()),"u1").reshape(128,128,128).copy(); near=np.zeros((40,40,40),bool); q=np.floor(p[M[I]]/4).astype(int)+4; q=q[((q>=0)&(q<40)).all(1)]; near[tuple(q.T)]=True; near=nd.binary_dilation(near,np.ones((3,3,3)),iterations=3)[4:36,4:36,4:36]
    v=np.argwhere((a>0)&np.kron(near,np.ones((4,4,4),bool)))
    if not len(v): return 0,0,0,0
    d,i=cKDTree(p).query(v,distance_upper_bound=9); g=np.isfinite(d); g[g]=M[I][i[g]]; h=np.zeros(len(v),bool)
    if H[I].any(): h=cKDTree(p[H[I]]).query(v,distance_upper_bound=6)[0]<6
    x=a[tuple(v.T)]; g|=h; lab=(x!=2)
    if g.any() and not DRY: a[tuple(v[g].T)]=0; open(f+".t","wb").write(Z.encode(a.tobytes())); os.replace(f+".t",f)
    return len(v),int((g&lab).sum()),int((g&(x>127)).sum()),int((h&lab).sum())
if __name__=="__main__":
    J=[f for V in sorted(glob.glob(sys.argv[2]+"/*-x[0-9]*[0-9].zarr")) for f in (V+"/"+".".join(map(str,c)) for c in W if (c>=0).all()) if os.path.exists(f)]
    with ProcessPoolExecutor(int(os.environ.get("JOBS","10"))) as e: R=np.array(list(e.map(one,J,chunksize=16))).sum(0)
    print("CUTPTS points",len(P),"marked %.3f (columns %.3f)"%(M.mean(),H.mean()),"files",len(J),"voxels looked at",R[0],"; labelled",R[1],"ink over half",R[2],", of these within 6 of the columns' points",R[3],"(dry)" if DRY else "taken out")
