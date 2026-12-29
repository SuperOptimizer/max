"""inkmap.py BLOCKS.lst FIRST OUT [THREADS]: the shards of 1024^3 of Paris 4's ink map at 4.8 um (the open bucket) for the first blocks of a list of z y x side in 2.4 um voxels, into OUT/0, sizes checked; a shard that is not there is empty.
inkmap.py --p4hmap BOXES.tsv OUT: the map's shards that the held-out p4h boxes touch, into OUT/0: to be looked at (air.py's ref), never trained on
inkmap.py --p4h BOXES.tsv OUT: Paris 4's own scan where the held-out p4h boxes are looked at: the 2.4 um shards (OUT/p4h24/0) and those of its 9.6 um level (OUT/p4/ct/2). Held out for good: folders no training list looks in"""
import sys,os,itertools,time,numpy as np,urllib.request as u; from concurrent.futures import ThreadPoolExecutor
D="https://dl.ash2txt.org/community-uploads/forrest/volcomp/PHercParis4/volumes/20260411134726-2.400um-0.2m-78keV-masked.zarr/"
S="https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHercParis4/representations/predictions/ink-3d/20260411134726-ink3d-20260926084000-student-v12A-25000-c7766be9-L1-fast-q1-c64-v0.3.2.vcd3d.zarr/0/"
G=[0]; t0=time.time()
def get(url,f):
    if os.path.exists(f): return True
    for t in range(8):
        try:
            with u.urlopen(u.Request(url,headers={"User-Agent":"Mozilla/5.0"}),timeout=60) as r:
                n=int(r.headers["Content-Length"]); os.makedirs(os.path.dirname(f),exist_ok=True); k=0
                with open(f+".part","wb") as h:
                    while (b:=r.read(1<<20)): h.write(b); k+=len(b)
            if k!=n: raise OSError("short")
            os.replace(f+".part",f); G[0]+=n; return True
        except u.HTTPError as e:
            if e.code in (403,404): return False
        except OSError: pass
        time.sleep(1+2*t)
    raise SystemExit("cannot get "+url)
if sys.argv[1]=="--p4h":
    O=sys.argv[3]; J=[]
    for lv,d,f in ((0,f"{O}/p4h24/0/",4),(2,f"{O}/p4/ct/2/",1)):
        get(f"{D}{lv}/zarr.json",d+"zarr.json"); W=set()
        for l in open(sys.argv[2]):
            o=np.array([int(float(v)) for v in l.split("\t")[1:4]])-8; lo=((o//192)*192-32)*f-32; hi=(((o+340+191)//192)*192+32)*f+32; W|=set(itertools.product(*[range(a//1024,(b-1)//1024+1) for a,b in zip(lo,hi)]))
        J+=[(f"{D}{lv}/c/%d/%d/%d"%k,d+"c/%d/%d/%d"%k) for k in sorted(W)]
elif sys.argv[1]=="--p4hmap":
    O=sys.argv[3]+"/0/"; get(S+"zarr.json",O+"zarr.json"); W=set()
    for l in open(sys.argv[2]):
        o=np.array([int(float(v)) for v in l.split("\t")[1:4]])*2; W|=set(itertools.product(*[range(a//1024,(a+639)//1024+1) for a in o]))
    J=[(S+"c/%d/%d/%d"%k,O+"c/%d/%d/%d"%k) for k in sorted(W)]
else:
    b=np.loadtxt(sys.argv[1],int)[:int(sys.argv[2])]; O=sys.argv[3]+"/0/"; assert (b[:,:3]%2048==0).all() and (b[:,3]==2048).all(); get(S+"zarr.json",O+"zarr.json"); J=[(S+"c/%d/%d/%d"%tuple(k),O+"c/%d/%d/%d"%tuple(k)) for k in b[:,:3]//2048]
with ThreadPoolExecutor(int(sys.argv[4]) if len(sys.argv)>4 else 12) as ex: r=list(ex.map(lambda j:get(*j),J))
print(f"{sum(r)} of {len(r)} shards held, {G[0]/1e9:.2f} GB, {time.time()-t0:.0f} s; INKMAPDONE")
