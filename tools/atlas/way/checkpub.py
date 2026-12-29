"""checkpub.py ID BASE [n]: are all volumes, .sha256 and maps of a strip on ash2txt, with the right sizes, and n of the volumes hashed whole"""
import sys,os,re,random,hashlib,urllib.request as U; from concurrent.futures import ThreadPoolExecutor as T
i,b,n=sys.argv[1],"https://dl.ash2txt.org/community-uploads/forrest/volcomp/"+sys.argv[2],int(sys.argv[3])
def ls(d): return set(re.findall(r'href="([^"?/][^"]*)"',U.urlopen(b+"/"+d+"/",timeout=60).read().decode()))-{"../"}
def size(p): return int(U.urlopen(U.Request(b+"/"+p,method="HEAD"),timeout=60).headers["Content-Length"])
V=ls("volumes"); M=ls("maps"); want=set(open(i+"/volumes.txt").read().split()); vt={v for v in V if v.endswith(".tar")}; sh={v[:-7] for v in V if v.endswith(".sha256")}
print(i,"volumes",len(vt),"of",len(want),"missing",sorted(want-vt)[:5],"too many",sorted(vt-want)[:5],"without .sha256",sorted(vt-sh)[:5])
L={f for f in os.listdir(i+"/maps") if f.endswith(".parquet")}; print(i,"maps",len(M&L),"of",len(L),"missing",sorted(L-M)[:5],"more there",len(M-L))
with T(12) as e:
    S=dict(zip(sorted(M&L),e.map(lambda f:size("maps/"+f),sorted(M&L)))); print(i,"maps of another size",[f for f,s in S.items() if s!=os.path.getsize(i+"/maps/"+f)][:5]); Z=list(e.map(lambda f:size("volumes/"+f),sorted(vt))); print(i,"volumes GB",round(sum(Z)/1e9,1),"smallest",min(Z))
    H=dict(zip(sorted(vt),e.map(lambda f:U.urlopen(b+"/volumes/"+f+".sha256",timeout=60).read().decode().split()[0],sorted(vt)))); print(i,"sha256 files that read as one",sum(bool(re.fullmatch("[0-9a-f]{64}",h)) for h in H.values()))
def whole(f):
    h=hashlib.sha256(); r=U.urlopen(b+"/volumes/"+f,timeout=60)
    while d:=r.read(1<<20): h.update(d)
    return f,h.hexdigest()==H[f]
with T(3) as e: print(i,"hashed whole",list(e.map(whole,random.Random(7).sample(sorted(vt),min(n,len(vt))))),flush=True)
