"""How near do the labels a net is taught from come to w029's labelled ground (the last test)? chk.py cn | v3 : BOX.tar files of the canonical set or of the readers' set; distance in mm between any voxel with a word and the nearest voxel of w029's own label volume (cells of 2 voxels)"""
import os,sys,glob,tarfile,json,numcodecs,numpy as np; from scipy.spatial import cKDTree
os.chdir(os.path.expanduser("~/inkgen/atlas")); um=9.596e-3; Z=numcodecs.Zstd(); W=os.path.expanduser("~/labels/set2/pherc1667-w029.zarr/"); s=2
def cells(b,c): v=np.frombuffer(Z.decode(b),"u1").reshape(128,128,128); m=(v>0).reshape(64,2,64,2,64,2).any((1,3,5)); return np.argwhere(m)*2+.5+128*np.array(c)
P=[]
for f in os.listdir(W):
    if f[0]!=".": P.append(cells(open(W+f,"rb").read(),[int(q) for q in f.split(".")]))
P=np.concatenate(P); T=cKDTree(P); C=np.array(sorted({tuple(q) for q in (P//128).astype(int)})); print("w029's label volume: %d cells, z %d-%d"%(len(P),P[:,0].min(),P[:,0].max()))
F=sorted(glob.glob("strips/1667cn/in/*/*.tar")) if sys.argv[1]=="cn" else sorted(glob.glob("strips/1667/w029chk/r/*.tar")); H=[]; best=9e9; tot=0
for f in F:
    n=0; lo=9e9
    with tarfile.open(f) as t:
        for m in (x for x in t if x.isfile()):
            a=m.name.split("/")
            if not a[0].endswith(".zarr") or a[0].endswith("-c8.zarr") or a[-1][0]==".": continue
            c=[int(q) for q in a[-1].split(".")]; n+=1
            if np.abs(C-c).max(1).min()>4: continue
            q=cells(t.extractfile(m).read(),c); k=(q//16).astype(int); u,v=np.unique(k,axis=0,return_inverse=True); e,_=T.query(u*16+8.,distance_upper_bound=360); q=q[np.isfinite(e)[v.ravel()]]
            if not len(q): continue
            d,_=T.query(q,distance_upper_bound=340); d=d[np.isfinite(d)]*um; H.append(np.histogram(d,np.arange(0,4.01,.25))[0]); lo=min(lo,d.min()) if len(d) else lo
    print(os.path.basename(f),n,"chunks","nearest %.2f mm"%lo if lo<9e9 else "none within 3.2 mm",flush=True); best=min(best,lo)
print("nearest of all: %.2f mm"%best); print("cells of 19 um by distance, from 0 in steps of .25 mm:",np.sum(H,0) if H else 0)
