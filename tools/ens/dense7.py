"""dense7.py DENSE.tsv DIR COUNTS [ONCE]: (on the training machine) the dense label volumes, taken up as soon as they are there
DENSE.tsv, a line a scroll: NAME and the folder that holds its OK.json, a URL, or a folder here (a volume that is not public comes from the private store: spot.py give). OK.json is written last by the builder: {"volume": "X.zarr", "files": {"PATH": {"bytes", "sha256"}}}. Of a volume on ash2txt only the head and the counts are fetched here, their sums compared; its chunks (.38 MB each, 200 GB for nine scrolls) are read ahead by feed.py with the scan's. A folder here is taken whole, every file's sum compared
Then DIR/X.zarr stands, its counts in COUNTS/X.npz, and DIR/NAME.ok says "X.zarr" and, if it lies afar, where. What is wrong is fetched again, five times; then the scroll waits a minute and is tried anew, so a volume that is still on its way up harms nothing. Looks every 60 s for what has come since and for lines new in DENSE.tsv (add7.sh; ONCE: one round)"""
import sys,os,json,time,hashlib,shutil,urllib.request
from concurrent.futures import ThreadPoolExecutor
def read(base,p):
    if "://" not in base: return open(os.path.join(base,p),"rb").read()
    return urllib.request.urlopen(urllib.request.Request(base.rstrip("/")+"/"+p,headers={"User-Agent":"curl/8"}),timeout=90).read()
def one(a):
    base,p,m,to=a; f=os.path.join(to,p); err=None
    if os.path.exists(f) and os.path.getsize(f)==m["bytes"] and hashlib.sha256(open(f,"rb").read()).hexdigest()==m["sha256"]: return 0
    for t in range(5):
        try:
            b=read(base,p)
            if len(b)==m["bytes"] and hashlib.sha256(b).hexdigest()==m["sha256"]:
                os.makedirs(os.path.dirname(f),exist_ok=True); open(f+".t","wb").write(b); os.replace(f+".t",f); return len(b)
            err=f"{p}: {len(b)} bytes, or another sum"
        except Exception as e: err=f"{p}: {type(e).__name__} {e}"[:150]
        time.sleep(1+3*t)
    raise OSError(err)
def main(tsv,D,C,once=False):
    os.makedirs(D,exist_ok=True); os.makedirs(C,exist_ok=True); said={}
    while True:
        L=[l.split()[:2] for l in open(tsv) if l.strip() and l[0]!="#"]; L=[(n,u) for n,u in L if not os.path.exists(f"{D}/{n}.ok")]
        if not L and once: print("DENSE7DONE",flush=True); return
        for n,u in L:
            try: ok=json.loads(read(u,"OK.json"))
            except Exception: continue
            v=ok["volume"].strip("/"); far="://" in u; F={p:m for p,m in ok["files"].items() if not far or p=="counts.npz" or p.startswith(v+"/") and p.endswith("zarr.json")}; t0=time.time(); T=f"{D}/{n}.t"; assert v.endswith(".zarr") and all(not p.startswith("/") and ".." not in p.split("/") for p in [v,*F])
            try:
                with ThreadPoolExecutor(int(os.environ.get("JOBS","24"))) as e: g=sum(e.map(one,[(u,p,m,T) for p,m in F.items()]))
                if not os.path.exists(f"{T}/{v}/0/zarr.json"): raise OSError("no 0/zarr.json in "+v)
            except OSError as e:
                if said.get(n)!=str(e): said[n]=str(e); print(time.strftime("%H:%M:%S",time.gmtime()),n,"waits:",e,flush=True)
                continue
            shutil.rmtree(f"{D}/{v}",ignore_errors=True); os.replace(f"{T}/counts.npz",f"{C}/{v[:-5]}.npz"); os.replace(f"{T}/{v}",f"{D}/{v}"); shutil.rmtree(T); s=sum(m["bytes"] for m in F.values()); open(f"{D}/{n}.ok.t","w",newline="\n").write(v+(" "+u.rstrip("/")+"/"+v if far else "")+"\n"); os.replace(f"{D}/{n}.ok.t",f"{D}/{n}.ok"); print(time.strftime("%H:%M:%S",time.gmtime()),"DENSE %s: %s, %d files here, %.2f GB, all sums right, %.0f s"%(n,v,len(F),s/1e9,time.time()-t0),flush=True)
        if once: return
        time.sleep(60)
if __name__=="__main__": main(*sys.argv[1:4],len(sys.argv)>4)
