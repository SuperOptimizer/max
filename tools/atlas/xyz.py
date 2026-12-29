"""xyz.py DIR [N0 N1]: the vertex grids of ATLAS-30K's files N0..N1, by one range request a row group: DIR/xyz/N.bin + N.idx.npy (row, off, H, W, zlib length; int32 1/64 voxel, x y z, -2^31 no vertex, differences along the row, bytes shuffled)
parts/N.parquet must be there; PHercParis4's rows are left out"""
import sys,os,io,zlib,time; A=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,A)
import numpy as np, pyarrow.parquet as pq, rr; from concurrent.futures import ThreadPoolExecutor
from meta import B,Q
D=sys.argv[1]; F=range(*map(int,sys.argv[2:4])) if len(sys.argv)>3 else range(59); os.makedirs(D+"/xyz",exist_ok=True); t0=time.time()
OUT=os.environ.get("LEAVE_OUT","PHercParis4")   # (Paris 4 came last, into files made anew)
def enc(g): o=np.diff(g,axis=2,prepend=np.zeros_like(g[:,:,:1])).astype("<i4"); return zlib.compress(o.view("u1").reshape(-1,4).T.tobytes(),6)
def dec(b,h,w): return np.cumsum(np.frombuffer(zlib.decompress(b),"u1").reshape(4,-1).T.copy().view("<i4").reshape(3,h,w),axis=2,dtype="i4")
def grid(v): return np.stack([np.asarray(l,"f4") for l in v]) if isinstance(v,(list,np.ndarray)) and len(v) and hasattr(v[0],"__len__") else np.asarray(v,"f4")
def one(i):
    o=f"{D}/xyz/{i}"
    if os.path.exists(o+".idx.npy"): return 0
    t=pq.read_table(f"{D}/parts/{i}.parquet",columns=["scroll"])["scroll"].to_pylist()
    if all(s==OUT for s in t): return 0
    r=Q(B+f"surfaces/train-{i:05d}-of-00059.parquet"); f=pq.ParquetFile(r,pre_buffer=False); I=[]; n=0; row=0
    with open(o+".bin","wb") as w:
        for g in range(f.metadata.num_row_groups):
            m=f.metadata.row_group(g); k=m.num_rows
            if any(s!=OUT for s in t[row:row+k]):
                C=[m.column(c) for c in range(m.num_columns) if m.column(c).path_in_schema.split(".")[0] in ("x","y","z")]; a=min(min(c.data_page_offset,c.dictionary_page_offset or 1<<60) for c in C); e=max(min(c.data_page_offset,c.dictionary_page_offset or 1<<60)+c.total_compressed_size for c in C)
                b=bytearray(e-a); r.p=a; got=0
                while got<e-a: got+=rr.R.readinto(r,memoryview(b)[got:])
                r.c={a:bytes(b)}; r.p=0; T=f.read_row_group(g,columns=["x","y","z"]).to_pydict()
                for j in range(k):
                    if t[row+j]==OUT: continue
                    v=np.stack([grid(T[c][j]) for c in "xyz"]); bad=(v<0).any(0); q=np.rint(np.maximum(v,0)*64).astype("i4"); q[:,bad]=-1; z=enc(q); I.append((row+j,n,q.shape[1],q.shape[2],len(z))); w.write(z); n+=len(z)
            row+=k
    np.save(o+".idx.npy",np.array(I,"i8")); print(i,len(I),"%.0f MB kept, all got %.0f MB, %.0f s"%(n/1e6,rr.R.got/1e6,time.time()-t0),flush=True); return len(I)
if __name__=="__main__":
    with ThreadPoolExecutor(int(os.environ.get("J","12"))) as e: print("XYZDONE",sum(e.map(one,F)))
