"""mendmaps.py: the maps of the mend test on one grid a surface: box0139/ink/{old,mended,wrong-way}.npz, v3, v4, st, mask u8 [3072][6880], 8 pixels a node, pixel 0 at row 276, column 19140; 0 not read, else p = (v - 1) / 254"""
import glob,json,os,numpy as np,pyarrow.parquet as pq
H=os.path.expanduser("~"); D=H+"/inkgen/atlas/new/mend0139/"; O=H+"/fibre/flat2d/box0139/ink/"; os.makedirs(O,exist_ok=True)
dup={}
for k,n in ((0,"old"),(1,"mended"),(2,"wrong-way")):
    A={c:np.zeros((384*8,860*8),"u1") for c in ("v3","v4","st","mask")}; s=0
    for p in sorted(glob.glob(D+f"maps/PHerc0139-mend{k}-*.parquet")):
        t=pq.read_table(p)
        for i in range(t.num_rows):
            T,L,h,w=(t[c][i].as_py() for c in ("top","left","height","width")); s+=1
            for c in A:
                a=np.frombuffer(t[c if c=="mask" else c+"_core"][i].as_buffer(),"u1").reshape(h,w); q=A[c][T:T+h,L:L+w]; dup[c]=dup.get(c,0)+int(((q>0)&(a>0)).sum()); np.copyto(q,a,where=q==0)
    np.savez_compressed(O+n+".npz",**A); print(n,s,"pieces, read %.2f cm2"%((A["mask"]>0).sum()*9.362e-4**2))
print("spent",json.load(open(H+"/win/spot/jobs/mend0139ink/state.json"))["spent"])
print("pixels that two pieces share, first kept",dup)
