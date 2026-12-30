"""regrade.py MAPS STRIP.json GRADES.u8 [OUT.tsv]: a strip's map files (after fade.py) cleared where the unwrap's last grades say "not read": a strip that was read before its unwrap had passed its last check (early.py). A pixel keeps its answers and its mask only where all four nodes round it are of grade 2 or 3 now, as in every other strip. The files are changed in place; prints the cm2 kept and cleared. The box files on ash2txt stay as the cards wrote them; the README says so"""
import sys,os,json,glob,numpy as np,pyarrow as pa,pyarrow.parquet as pq
from concurrent.futures import ProcessPoolExecutor
def good(S,g): G=np.memmap(g,"u1","r",shape=(S["h"],S["w"]))>=2; return G[:-1,:-1]&G[1:,:-1]&G[:-1,1:]&G[1:,1:]
def one(a):
    f,s,g=a; S=json.load(open(s)); q=np.load(g,mmap_mode="r"); k=8*S["um"]/9.362; t=pq.read_table(f); K=[c for c in t.column_names if (c.endswith("_core") or c=="mask") and (pa.types.is_binary(y:=t.schema.field(c).type) or pa.types.is_large_binary(y))]; K.sort(key=lambda c:c=="mask"); new={c:[] for c in K}; n=[0,0]
    T,L,H,W=(t.column(c).to_numpy().astype(int) for c in ("top","left","height","width"))
    for j in range(t.num_rows):
        y=np.clip(((T[j]+np.arange(H[j]))/k).astype(int),0,q.shape[0]-1); x=np.clip(((L[j]+np.arange(W[j]))/k).astype(int),0,q.shape[1]-1); m=np.asarray(q[y[0]:y[-1]+1,x[0]:x[-1]+1])[y-y[0]][:,x-x[0]]   # (only the piece's own window: whole rows of a strip of 200,000 columns took ten minutes)
        for c in K: v=np.frombuffer(t.column(c)[j].as_buffer(),"u1").reshape(H[j],W[j]); c==K[0] and (n.__setitem__(0,n[0]+int(((v>0)&m).sum())),n.__setitem__(1,n[1]+int(((v>0)&~m).sum()))); new[c].append((v*m).astype("u1").tobytes())
    for c in K: t=t.set_column(t.column_names.index(c),c,pa.array(new[c],t.schema.field(c).type))
    pq.write_table(t,f+".t",compression="zstd",compression_level=3,row_group_size=32,use_dictionary=False); os.replace(f+".t",f); return n
def main(maps,strip,grades,jobs=8):
    S=json.load(open(strip)); q=maps.rstrip("/")+"-good.npy"; np.save(q,good(S,grades)); F=sorted(glob.glob(maps+"/*.parquet")); assert F
    with ProcessPoolExecutor(jobs) as e: N=np.array(list(e.map(one,[(f,strip,q) for f in F]))).sum(0)*(9.362e-4)**2
    os.remove(q); return float(N[0]),float(N[1])
if __name__=="__main__": print("REGRADED: %.1f cm2 kept, %.1f cm2 cleared"%main(*sys.argv[1:4]))
