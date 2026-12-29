"""fetch1.py N [THREADS]: whole shards of the first N blocks of order.txt and of val.txt: Paris 4's scan at 2.4 um (dl.ash2txt, volcomp q 8) and the ink map at 4.8 um (the bucket, +-1), sizes checked; stops while under FREE GB (10) are free.
Writes have.txt: z y x of every block that is whole on disk"""
import os,sys,json,time,shutil,itertools,threading,urllib.request as u
from concurrent.futures import ThreadPoolExecutor
D="https://dl.ash2txt.org/community-uploads/forrest/volcomp/PHercParis4/volumes/20260411134726-2.400um-0.2m-78keV-masked.zarr/0/"
S="https://vesuvius-challenge-open-data.s3.amazonaws.com/PHercParis4/representations/predictions/ink-3d/20260411134726-ink3d-20260926084000-student-v12A-25000-c7766be9-L1-fast-q1-c64-v0.3.2.vcd3d.zarr/0/"
O="/root/ph1/"; FREE=float(os.environ.get("FREE","10")); B=[0]; L=threading.Lock(); T=time.time()
def get(url,f):
    if os.path.exists(f): return True
    if shutil.disk_usage("/root").free<FREE*1e9: raise SystemExit("disk")
    for t in range(8):
        try:
            with u.urlopen(u.Request(url,headers={"User-Agent":"zarr-fetch"}),timeout=60) as r:
                n=int(r.headers["Content-Length"]); os.makedirs(os.path.dirname(f),exist_ok=True); k=0
                with open(f+".part","wb") as h:
                    while (b:=r.read(1<<20)): h.write(b); k+=len(b)
            if k!=n: raise OSError("short")
            os.replace(f+".part",f)
            with L: B[0]+=n
            return True
        except u.HTTPError as e:
            if e.code in (403,404): return False    # (an empty shard: zeros)
        except OSError: pass
        time.sleep(1+2*t)
    raise SystemExit("cannot get "+url)
get(D+"zarr.json",O+"ct/0/zarr.json"); get(S+"zarr.json",O+"ink/0/zarr.json")
N=int(sys.argv[1]); W=int(sys.argv[2]) if len(sys.argv)>2 else 10
K=[tuple(map(int,l.split()[:3])) for f in ("val.txt","order.txt") for l in open(O+f)]; K=K[:4+N]
def one(k):
    try:
        ok=get(S+"c/%d/%d/%d"%k,O+"ink/0/c/%d/%d/%d"%k)
        for e in itertools.product((0,1),repeat=3): get(D+"c/%d/%d/%d"%tuple(2*a+b for a,b in zip(k,e)),O+"ct/0/c/%d/%d/%d"%tuple(2*a+b for a,b in zip(k,e)))
        return k if ok else None
    except SystemExit as e: return str(e)
H=[]; stop=""
with ThreadPoolExecutor(W) as ex:
    for i,r in enumerate(ex.map(one,K)):
        if isinstance(r,tuple): H.append(r); open(O+"have.txt","w").write("".join("%d %d %d\n"%k for k in H))
        elif r: stop=r
        if i%20==19: print(f"{i+1} of {len(K)}, {B[0]/1e9:.1f} GB, {B[0]/1e6/(time.time()-T):.0f} MB/s",flush=True)
print(len(H),"blocks whole,",f"{B[0]/1e9:.2f} GB, {time.time()-T:.0f} s",stop,"FETCHDONE")
