"""cutball.py POINTS.npz R LABDIR: every labelled voxel within R voxels of the points (zyx, voxels of the scan), on whatever turn, becomes unknown, blank by place too; in cells of 4 voxels, each whole if any of it may lie so near. DRY=1: only counts what is left. For ground that is held out with a rim in space"""
import sys,os,glob,numpy as np,numcodecs; from scipy.spatial import cKDTree; from concurrent.futures import ProcessPoolExecutor
P=np.unique(np.load(sys.argv[1])["zyx"].astype(int)//4,axis=0)*4+1.5; R=float(sys.argv[2]); T=cKDTree(P); DRY="DRY" in os.environ; r=R+2*1.5*3**.5
def one(f):
    k=np.array([int(v) for v in os.path.basename(f).split(".")])*128; d0=T.query(k+63.5)[0]
    if d0>r+111: return 0,0,0
    q=np.indices((32,32,32)).reshape(3,-1).T*4+1.5+k; m=(T.query(q,distance_upper_bound=r)[0]<=r).reshape(32,32,32)
    if not m.any(): return 0,0,0
    Z=numcodecs.Zstd(5); a=np.frombuffer(Z.decode(open(f,"rb").read()),"u1").reshape(128,128,128).copy(); M=np.kron(m,np.ones((4,4,4),bool)); x=a[M]; n=(int((x>0).sum()),int(((x>0)&(x!=2)).sum()),int((x>127).sum()))
    if n[0] and not DRY: a[M]=0; open(f+".t","wb").write(Z.encode(a.tobytes())); os.replace(f+".t",f)
    return n
if __name__=="__main__":
    lo,hi=P.min(0)-r-128,P.max(0)+r+128; J=[f for V in sorted(glob.glob(sys.argv[3]+"/*-x[0-9]*[0-9].zarr")) for f in glob.glob(V+"/[0-9]*.[0-9]*.[0-9]*") if not f.endswith(".t") and all(l<=int(c)*128<=h for c,l,h in zip(os.path.basename(f).split("."),lo,hi))]
    with ProcessPoolExecutor(int(os.environ.get("JOBS","10"))) as e: N=np.array(list(e.map(one,J,chunksize=8))+[(0,0,0)]).sum(0)
    print("CUTBALL points",len(P),"R",R,"files",len(J),"voxels",N[0],"; labelled",N[1],"ink over half",N[2],"(dry)" if DRY else "taken out")
