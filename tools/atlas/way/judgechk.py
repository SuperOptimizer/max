"""judgechk.py ID JOB: a judge list's finished boxes home (strips/ID/t), each checked: only ground inside the judge's z, no taught tar, the volume at the box's own nodes against the maps' mean; and how much papyrus the volume holds"""
import http.client,time,sys,io,os,json,re,tarfile,hashlib,subprocess,urllib.request,zstandard,tempfile,numpy as np,pyarrow.parquet as pq
from numcodecs import Zstd
def whole(l):   # (a line that breaks: go on where it stopped)
    b=b""
    for _ in range(60):
        try:
            with urllib.request.urlopen(urllib.request.Request(l["url"],headers={"Range":"bytes=%d-"%len(b)} if b else {}),timeout=60) as r:
                while c:=r.read(1<<16): b+=c
        except (OSError,http.client.HTTPException): time.sleep(2)
        if len(b)>=l["size"]: return b
    return b
H=os.path.expanduser("~").replace(chr(92),"/"); os.chdir(H+"/inkgen/atlas"); sys.path[:0]=[H+"/max-wt/atlas/tools/atlas",H+"/max-wt/atlas/tools",H+"/max-wt/atlas/tools/atlas/way"]; import strip,cuttop
i,job=sys.argv[1:3]; O=f"strips/{i}/t"; os.makedirs(O,exist_ok=True); s=subprocess.run([sys.executable,"strips/joblinks.py",job,f"strips/{i}"],capture_output=True,text=True).stdout; L=json.loads(s[s.index("["):s.rindex("]")+1]); tot=0
for l in sorted(L,key=lambda l:l["path"]):
    b=os.path.basename(l["path"])[4:-8]; d=whole(l); assert hashlib.sha256(d).hexdigest()==l["sha256"]; F=[]
    with tarfile.open(fileobj=zstandard.ZstdDecompressor().stream_reader(io.BytesIO(d)),mode="r|") as t:
        for m in t:
            if m.isfile(): n=os.path.basename(m.name); F.append(n); open(f"{O}/{n}","wb").write(t.extractfile(m).read())
    taught=[n for n in F if n.endswith(".tar") and "HELDOUT-TOP" not in n]; H0=[n for n in F if n.endswith("HELDOUT-TOP.tar")]
    if not H0: print(b,"no volume;",F); continue
    a,z=cuttop.reach(f"{O}/{H0[0]}"); T=tarfile.open(f"{O}/{H0[0]}"); M={m.name.split(".zarr/")[1]:m for m in T if m.isfile() and b+".zarr/" in m.name}; tsv=T.extractfile([n for n in T.getnames() if n.endswith(".tsv")][0]).read().decode().splitlines(); h=tsv[0].split("\t"); cm=sum(float(x.split("\t")[h.index("read_cm2")]) for x in tsv[1:]); tot+=cm
    with tempfile.TemporaryDirectory(dir="strips/tmpv",ignore_cleanup_errors=True) as D:
        P,J=strip.unbox(open(f"new/{i}/pub/boxes/{b}.npz","rb").read(),D); px=8*J["um"]/9.362; C={}; V=[]; S=[]; zz=[]
        for p in [n for n in F if n.endswith(".parquet")][:2]:
            for r in pq.read_table(f"{O}/{p}").to_pylist()[:60]:
                ii,j=map(int,re.search(r"-r(\d+)-c(\d+)",r["id"]).groups()); x=np.load(f"{D}/pieces/{ii*1000000+j}.npz")["x"]*2-.5; w=r["width"]; m=np.frombuffer(r["mask"],"u1").reshape(-1,w); N=[k for k in r if re.match(r"(v3|v4|st)_core$",k)]; Q=np.mean([np.frombuffer(r[k],"u1").reshape(-1,w).astype(float) for k in N],0); assert len(N)==3
                for e in range(8,84,2):
                    for c in range(8,84,2):
                        y,q=round((ii+e)*px)-r["top"],round((j+c)*px)-r["left"]
                        if not(0<=y<m.shape[0] and 0<=q<w) or m[y,q]<2 or not np.isfinite(x[e,c]).all(): continue
                        v=np.rint(x[e,c]).astype(int); k=".".join(str(t//128) for t in v)
                        if k not in C: C[k]=np.frombuffer(Zstd().decode(T.extractfile(M[k]).read()),"u1").reshape(128,128,128) if k in M else None
                        u=0 if C[k] is None else int(C[k][tuple(v%128)])
                        if u>=3: V.append(u); S.append(Q[y,q]); zz.append(v[0])
    print(b,"TAUGHT TAR" if taught else "no taught tar","volume z",a,z,"| %.1f cm2 in the volume |"%cm,len(V),"nodes, r %.3f, off %.1f, z %s-%s"%(np.corrcoef(V,S)[0,1],np.median(np.abs(np.array(V)-S)),min(zz),max(zz)) if len(V)>9 else "few nodes",flush=True)
print("together %.1f cm2"%tot)
