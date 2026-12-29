"""twopts.py PARQUET OUT.npz: the points of both faces of PHerc1667's turns (scrollprize/datasets, pherc1667-two-faced, MIT) on the grid of level 2 (9.596 um), each voxel once, with its turn and how far the nearest point of the other face lies (up to 40 voxels): for twoface.py"""
import sys,collections,numpy as np,pyarrow.parquet as pq; from scipy.spatial import cKDTree
W=collections.defaultdict(list); A={}
for b in pq.ParquetFile(sys.argv[1]).iter_batches(4096,columns=["group","winding","points_zyx"]):
    g=b["group"].to_pylist(); w=b["winding"].to_pylist(); p=b["points_zyx"]; o=p.offsets.to_numpy(); v=p.values.values.to_numpy(zero_copy_only=False).reshape(-1,3)
    for i,k in enumerate(g):
        if k in ("recto","verso"): a=v[o[i]:o[i+1]]; W[k].append(np.concatenate([a,np.full((len(a),1),w[i],a.dtype)],1))
for k in W: x=np.concatenate(W[k]); u,i=np.unique(np.rint((x[:,:3]+.5)/4-.5).astype("i4"),axis=0,return_index=True); A[k]=(u,x[i,3].astype("i1")); print(k,len(x),"points,",len(u),"voxels")
r,v=A["recto"],A["verso"]; q=lambda a,b: np.minimum(cKDTree(b).query(a,distance_upper_bound=40,workers=16)[0],99).astype("f2"); np.savez_compressed(sys.argv[2],recto=r[0].astype("u2"),verso=v[0].astype("u2"),dr=q(r[0],v[0]),dv=q(v[0],r[0]),wr=r[1],wv=v[1])
