"""topreaders.py PTS.npz MAPS_DIR OUT_PREFIX: what each reader (V3, V4, Studio; the core's side) says at a judge's points (toppts.py, rc in nodes of 8 pixels), from the inking machine's own maps (BOX-NN.parquet: pieces of the strip, a pixel a voxel), as OUT_PREFIX-v3.npy ..: 1 + 254 p, 0: not read; for topscore.py loo: each reader against the other two, and the net against the same two"""
import sys,glob,numpy as np,pyarrow.parquet as q
Z=np.load(sys.argv[1]); rc=Z["rc"]; T=Z["t"]; r=np.rint(rc[:,0]*8).astype(np.int64); c=np.rint(rc[:,1]*8).astype(np.int64); N=("v3","v4","st"); O={n:np.zeros(len(r),"u1") for n in N}; o=np.argsort(c,kind="stable"); cs=c[o]; k=0
for f in sorted(glob.glob(sys.argv[2]+"/*-x*-[0-9][0-9].parquet")):
    if "fine" in f: continue
    p=q.ParquetFile(f)
    for g in range(p.metadata.num_row_groups):
        t=p.read_row_group(g).to_pydict()
        for i in range(len(t["id"])):
            a,b,h,w=(t[n][i] for n in ("top","left","height","width")); s=o[np.searchsorted(cs,b):np.searchsorted(cs,b+w)]; s=s[(r[s]>=a)&(r[s]<a+h)]
            if not len(s): continue
            k+=1; y,x=r[s]-a,c[s]-b; m=np.frombuffer(t["mask"][i],"u1").reshape(h,w)[y,x]>0
            for n in N: v=np.frombuffer(t[n+"_core"][i],"u1").reshape(h,w)[y,x]; O[n][s[m]]=1+np.rint(v[m]*(254/255)).astype("u1")
for n in N: np.save(sys.argv[3]+"-"+n+".npy",O[n])
A=np.stack([O[n] for n in N]).astype(float); ok=(A>0).all(0)&(T>2); m=A.mean(0)
print(k,"pieces; read by all three at %.3f of the points; their mean here against the label there: r %.3f, median difference %.1f of 254"%((A>0).all(0).mean(),np.corrcoef(m[ok],T[ok])[0,1],np.median(T[ok]-m[ok])))
