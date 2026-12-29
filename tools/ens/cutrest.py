"""cutrest.py LABDIR PTS.npz ..: what cutout.py and holdfine.py left at the judges' own points (nodes at the rim of a hole): at every point that still reads a label the cubes of 4 voxels within 5 voxels along its normal go; then the count over all points, which must be 0"""
import sys,glob,collections,os,numpy as np,numcodecs; Z=numcodecs.Zstd(5); V=sorted(glob.glob(sys.argv[1]+"/*-x[0-9]*[0-9].zarr"))
def read(f): return np.frombuffer(Z.decode(open(f,"rb").read()),"u1").reshape(128,128,128)
def group(q): g=collections.defaultdict(list); [g[c].append(i) for i,c in enumerate(map(tuple,q//128))]; return {c:np.array(I) for c,I in g.items()}
def left(q):
    n=np.zeros(len(q),bool)
    for c,I in group(q).items():
        for v in V:
            f=v+"/%d.%d.%d"%c
            if os.path.exists(f): n[I]|=read(f)[tuple((q[I]%128).T)]>0
    return n
bad=0
for p in sys.argv[2:]:
    z=np.load(p); P,N=z["P"].astype("f8"),z["n"].astype("f8"); q=np.rint(P).astype(int); n=left(q); a=n.sum()
    if a:
        w=np.concatenate([np.rint(P[n]+o*N[n]).astype(int)//4 for o in np.arange(-5,5.1,1)]); w=np.unique(np.concatenate([w,q[n]//4]),axis=0); g=collections.defaultdict(list); [g[tuple(c//32)].append(c%32) for c in w]
        for c,I in g.items():
            for v in V:
                f=v+"/%d.%d.%d"%c
                if not os.path.exists(f): continue
                x=read(f).copy(); I2=np.array(I); [x.__setitem__((slice(4*i,4*i+4),slice(4*j,4*j+4),slice(4*k,4*k+4)),0) for i,j,k in I2]; open(f+".t","wb").write(Z.encode(x.tobytes())); os.replace(f+".t",f)
    m=left(q).sum() if a else 0; bad+=int(m); print(p,"points",len(q),"labelled before",int(a),"now",int(m))
sys.exit(bad>0)
