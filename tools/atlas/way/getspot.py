"""getspot.py DIR [--maps] < links (spot.py links JOB/out): results of rented cards into DIR/in/PIECE/, hashes checked, maps to DIR/maps; prints names only"""
import sys,os,json,hashlib,http.client,io,tarfile,time,urllib.request,zstandard,pyarrow.parquet as pq
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0,os.path.expanduser("~/max-wt/spot/tools/rent")); import wire   # (one limit for all programs on the laptop's line)
def room(gb=40):   # the laptop's disk: a program that writes much waits while less is free (28 December 2026: 50 GB went and came back within ten minutes)
    import shutil,time; t=0
    while shutil.disk_usage(os.path.expanduser("~")).free<gb*1e9:
        if t%20==0: print("waiting: under",gb,"GB free",flush=True)
        t+=1; time.sleep(30)
class Slow:
    def __init__(s,r): s.r=r
    def read(s,n=-1): b=s.r.read(min(n,1<<16) if n and n>0 else 1<<16); wire.take(len(b)); return b
D=sys.argv[1]; MO="--maps" in sys.argv   # --maps: the maps alone, to look at; the rest goes from the store straight to ash2txt
s=sys.stdin.read(); L=json.loads(s[s.index("["):])
def one(f):
    room()
    n=os.path.basename(f["path"]); p=n[:-8]; o=f"{D}/look/{p}" if MO else f"{D}/in/{p}"
    if not n.endswith(".tar.zst") or os.path.exists(o): return
    b=b""; err=""
    for t in range(40):   # (a line that breaks: go on where it stopped)
        try:
            with urllib.request.urlopen(urllib.request.Request(f["url"],headers={"Range":"bytes=%d-"%len(b)} if b else {}),timeout=60) as r:
                if b and r.status!=206: b=b""
                while (c:=r.read(1<<16)): b+=c; wire.take(len(c))
        except (OSError,http.client.HTTPException) as e: err=type(e).__name__; time.sleep(2)
        if len(b)>=f["size"]: break
    if len(b)!=f["size"]: return print(p,"not fetched",err,len(b),"of",f["size"])
    if hashlib.sha256(b).hexdigest()!=f["sha256"]: return print(p,"wrong hash")
    q=o+".new"; os.makedirs(q,exist_ok=True); m=0
    with tarfile.open(fileobj=zstandard.ZstdDecompressor().stream_reader(io.BytesIO(b)),mode="r|") as T:
        for t in T:
            k=os.path.basename(t.name)
            if not t.isfile() or not k or MO and k.endswith(".tar"): continue
            d=f"{D}/maps/{k}" if k.endswith(".parquet") else f"{q}/{k}"
            if os.path.exists(d): continue
            with open(d+".t","wb") as g:
                r=T.extractfile(t)
                while (c:=r.read(1<<22)): g.write(c)
            os.replace(d+".t",d); m+=1
    os.replace(q,o); print(p,"in",m,"files",flush=True)
def quick(f):   # --maps: the archive's names are in order, BOX-NN.parquet before BOX.tar; so read the stream only up to the first name that is no map (a quarter of the bytes). No sum over the archive then: every map is read once in full instead, and compared with files.tsv when the maps are public
    room()
    n=os.path.basename(f["path"]); p=n[:-8]; o=f"{D}/look/{p}"
    if not n.endswith(".tar.zst") or os.path.exists(o): return
    for t in range(4):
        try:
            N=[]; last=""; end=0; os.makedirs(o+".new",exist_ok=True)
            with urllib.request.urlopen(f["url"],timeout=60) as r, tarfile.open(fileobj=zstandard.ZstdDecompressor().stream_reader(Slow(r)),mode="r|") as T:
                for m in T:
                    k=os.path.basename(m.name)
                    if not m.isfile(): continue
                    assert k>last,"names out of order"; last=k
                    if not k.endswith(".parquet"): end=1; break
                    d=f"{D}/maps/{k}"; h=T.extractfile(m); g=open(d+".t","wb"); c=1
                    while c: c=h.read(1<<20); g.write(c)
                    g.close(); assert os.path.getsize(d+".t")==m.size; pq.read_table(d+".t"); os.replace(d+".t",d); N.append(k)
            assert N,"no maps in it"; json.dump(N,open(o+".new/maps.json","w")); os.replace(o+".new",o); return print(p,len(N),"maps, quick",flush=True)
        except AssertionError as e: return print(p,"stopped:",e,flush=True)
        except Exception as e: err=type(e).__name__
    print(p,"not fetched",err,flush=True)
with ThreadPoolExecutor(3) as e: list(e.map(quick if MO else one,L))
