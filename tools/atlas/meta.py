"""meta.py DIR: the small columns of ATLAS-30K's table by range requests, DIR/parts/N.parquet"""
import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import pyarrow.parquet as pq, pyarrow as pa, rr; from concurrent.futures import ThreadPoolExecutor
B="https://huggingface.co/datasets/Qualzz20/ATLAS-30K/resolve/b1761069bea4b9aa3fe8f788c8417e5dd18b7fed/"
C=["id","scroll","scan","scan_level","ct_source","voxel_um","centre_xyz","box_min_xyz","box_max_xyz","size_vx","area_cm2","n_fibers","group_uuid","n_partners"]
class Q(rr.R):
    def __init__(s,u): super().__init__(u); s.c={}; s.t0=s.n-(1<<20); s.p=s.t0; s.tail=bytearray(1<<20); super().readinto(memoryview(s.tail)); s.p=0
    def readinto(s,b):
        n=min(len(b),s.n-s.p)
        if n<=0: return 0
        if s.p>=s.t0: b[:n]=s.tail[s.p-s.t0:s.p-s.t0+n]; s.p+=n; return n
        for a,d in s.c.items():
            if a<=s.p and s.p+n<=a+len(d): b[:n]=d[s.p-a:s.p-a+n]; s.p+=n; return n
        d=bytearray(max(n,4096)); p=s.p; k=super().readinto(memoryview(d)); s.c[p]=bytes(d[:k]); m=min(n,k); s.p=p+m; b[:m]=d[:m]; return m
def one(i):
    o=f"{sys.argv[1]}/parts/{i}.parquet"
    if os.path.exists(o): return pq.read_table(o)
    r=Q(B+f"surfaces/train-{i:05d}-of-00059.parquet"); f=pq.ParquetFile(r,pre_buffer=False); T=[]
    for g in range(f.metadata.num_row_groups): T.append(f.read_row_group(g,columns=C)); r.c.clear()
    t=pa.concat_tables(T); t=t.append_column("file",pa.array([i]*len(t))).append_column("row",pa.array(range(len(t)))); pq.write_table(t,o+".t"); os.replace(o+".t",o); return t
if __name__=="__main__":
  os.makedirs(sys.argv[1]+"/parts",exist_ok=True)
  with ThreadPoolExecutor(20) as e: T=list(e.map(one,range(59)))
  print(sum(map(len,T)),"rows",rr.R.got/1e6,"MB")
