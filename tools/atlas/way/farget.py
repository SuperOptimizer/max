"""farget.py FOLDER < JSON {"maps": [names], "links": [{url, sha256}, ..]}: on a rented machine: a strip's maps out of the store's box files (the same bytes as on ash2txt: storepub.py read those back) into FOLDER, before fardraw.py, which then fetches from ash2txt only what is missing. The links come on stdin and are never written; a box file is read until all its maps are there (they lie before the label volume, three quarters of the file): then every map must open and hold as many pieces as its pages say; only a file read to its end can be held against its hash"""
import sys,os,io,json,hashlib,tarfile,time,urllib.request,zstandard; from concurrent.futures import ThreadPoolExecutor as E
import pyarrow.parquet as pq
J=json.load(sys.stdin); D=sys.argv[1].rstrip("/")+"/"; W=set(J["maps"]); os.makedirs(D,exist_ok=True); T0=time.time()
class R(io.RawIOBase):
    def __init__(s,u): s.r,s.h,s.n=urllib.request.urlopen(u,timeout=60),hashlib.sha256(),0
    def readable(s): return True
    def readinto(s,b): d=s.r.read(len(b)); s.h.update(d); s.n+=len(d); b[:len(d)]=d; return len(d)
def one(l):
    L=[]; b=os.path.basename(l["box"]); need={n for n in W if n.rsplit("-",1)[0]==b}
    for t in range(3):
        try:
            h=R(l["url"]); q_=io.BufferedReader(h,1<<22); L=[]; got=set()
            with tarfile.open(fileobj=zstandard.ZstdDecompressor().stream_reader(q_),mode="r|") as q:
                for m in q:
                    n=os.path.basename(m.name)
                    if not m.isfile() or n not in need: continue
                    got.add(n)
                    if not os.path.exists(D+n): p=f"{D}{n}.{os.getpid()}.s"; open(p,"wb").write(q.extractfile(m).read()); L.append((p,D+n))
                    if got==need: break
            if got!=need:
                while q_.read(1<<22): pass
                assert h.h.hexdigest()==l["sha256"],"hash"
            for a,_ in L: assert pq.read_table(a,columns=["id"]).num_rows==pq.ParquetFile(a).metadata.num_rows>0
            h.r.close(); [os.replace(a,c) for a,c in L]; return len(L),h.n
        except Exception as e: why=type(e).__name__; [os.remove(a) for a,_ in L if os.path.exists(a)]; time.sleep(2)
    print("a box not fetched:",why,flush=True); return 0,0
with E(8) as e: r=list(e.map(one,J["links"]))
k=sum(os.path.exists(D+n) for n in W); print(f"FROM THE STORE {sum(a for a,_ in r)} maps, {sum(b for _,b in r)/1e9:.1f} GB read, {k} of {len(W)} there, {time.time()-T0:.0f} s",flush=True)
