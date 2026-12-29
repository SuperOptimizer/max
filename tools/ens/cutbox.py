"""cutbox.py BOXES.json LABDIR: every labelled voxel inside one of these boxes (z0 y0 x0 z1 y1 x1, the labels' voxels; their margin already in them) becomes unknown, blank by place too, on whatever turn. For held-out ground given as boxes with 2.5 mm round them (PHerc1667: w029, strips/1667/hold.json). DRY=1: only counts what is left"""
import sys,os,glob,json,numpy as np,numcodecs; from concurrent.futures import ProcessPoolExecutor
B=np.array(json.load(open(sys.argv[1])),float); LO=np.floor(B[:,:3]).astype(int); HI=np.ceil(B[:,3:]).astype(int)+1; DRY="DRY" in os.environ
def one(f):
    k=np.array([int(v) for v in os.path.basename(f).split(".")])*128; I=np.flatnonzero(((LO<k+128)&(HI>k)).all(1))
    if not len(I): return 0,0,0
    Z=numcodecs.Zstd(5); a=np.frombuffer(Z.decode(open(f,"rb").read()),"u1").reshape(128,128,128).copy(); M=np.zeros(a.shape,bool)
    for i in I: M[tuple(slice(max(p,0),max(q,0)) for p,q in zip(LO[i]-k,HI[i]-k))]=True
    x=a[M]; n=(int((x>0).sum()),int(((x>0)&(x!=2)).sum()),int((x>127).sum()))
    if n[0] and not DRY: a[M]=0; open(f+".t","wb").write(Z.encode(a.tobytes())); os.replace(f+".t",f)
    return n
if __name__=="__main__":
    J=[f for V in sorted(glob.glob(sys.argv[2]+"/*-x[0-9]*[0-9].zarr")) for f in glob.glob(V+"/[0-9]*.[0-9]*.[0-9]*")]
    with ProcessPoolExecutor(int(os.environ.get("JOBS","8"))) as e: R=np.array(list(e.map(one,J,chunksize=32))).reshape(-1,3).sum(0)
    print("CUTBOX",len(B),"boxes,",len(J),"files, voxels",R[0],"; labelled",R[1],"ink over half",R[2],"(dry: left)" if DRY else "taken out")
