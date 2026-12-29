"""what phase 2 has to fetch: by item the 1.23 mm cells a crop of 2.46 mm round any labelled cell can read, inside each scan, and the bytes: measured on 24 random cells of each scan's copy on dl.ash2txt"""
import sys,json,time,numpy as np,urllib.request as u; sys.path.insert(0,os.path.expanduser("~/ink/diag3"))
import os; os.chdir(os.path.expanduser("~/ink/diag3")); from tps import Reg
from concurrent.futures import ThreadPoolExecutor
from scipy import ndimage as ndi
B="https://dl.ash2txt.org/community-uploads/forrest/volcomp/"
def get(p,a=None,n=None,last=None):
    h={"User-Agent":"Mozilla/5.0"}
    if last: h["Range"]="bytes=-%d"%last
    elif a is not None: h["Range"]="bytes=%d-%d"%(a,a+n-1)
    for k in range(5):
        try: return u.urlopen(u.Request(B+p,headers=h),timeout=60).read()
        except u.HTTPError as e:
            if e.code==404: return None
            time.sleep(1+k)
        except Exception: time.sleep(1+k)
L=np.load("reg/cellist.npz"); r=np.random.default_rng(3)
# item, scan, its um, the labels' um, transform (None: same grid times ratio), moving is fine
V=[("p4","PHercParis4/volumes/20260411134726-2.400um-0.2m-78keV-masked.zarr",2.4,9.6,None,0),("1667","PHerc1667/volumes/20251217075048-2.399um-0.2m-78keV-masked.zarr",2.399,9.596,None,0),
("0841","PHerc0841/volumes/20260319124803-2.403um-0.2m-77keV-masked.zarr",2.403,9.366,"0841",1),("0139","PHerc0139/volumes/20260102150214-2.399um-0.2m-78keV-masked.zarr",2.399,9.362,"0139",1),("0814","PHerc0814/volumes/20260309142202-2.399um-0.2m-78keV-masked.zarr",2.399,9.362,"0814",1),
("0009b","PHerc0009B/volumes/20250820154339-2.401um-0.3m-77keV-masked.zarr",2.401,8.64,"0009B",0),("0500p2","PHerc0500P2/volumes/20250526151718-2.215um-0.4m-111keV-masked.zarr",2.215,9.362,"0500P2",1),("0343p","PHerc0343P/volumes/20260304131111-2.215um-0.4m-111keV-masked.zarr",2.215,8.64,"0343P",0),
("0814","PHerc0814/volumes/20261223201937-9.362um-1.2m-113keV-vctomo-pag1000-masked.zarr",9.362,9.362,None,0),("0139","PHerc0139/volumes/20261223220525-9.362um-1.2m-113keV-vctomo-pag1000-masked.zarr",9.362,9.362,None,0),("0009b","PHerc0009B/volumes/20261223152530-8.640um-1.2m-116keV-vctomo-pag1000-masked.zarr",8.64,8.64,None,0),
("0172","PHerc0172/volumes/20261206143101-7.910um-53keV-vctomo-pag80-masked.zarr",7.91,7.91,None,0),("0306b","PHerc0306B/volumes/20261202112005-8.640um-1.2m-116keV-vctomo-pag1000-masked.zarr",8.64,8.64,None,0),("0343","PHerc0343/volumes/20261223155043-8.640um-1.2m-116keV-vctomo-pag1000-masked.zarr",8.64,8.64,None,0),
("0343p","PHerc0343P/volumes/20261223151716-8.640um-1.2m-116keV-vctomo-pag1000-masked.zarr",8.64,8.64,None,0),("0358","PHerc0358/volumes/20261223203033-9.362um-1.2m-113keV-vctomo-pag1000-masked.zarr",9.362,9.362,None,0),("1447","PHerc1447/volumes/20261223155235-8.640um-1.2m-116keV-vctomo-pag1000-masked.zarr",8.64,8.64,None,0)]
tot=0
for s,v,uf,ul,tr,mf in V[int(sys.argv[1]):]:
    m=json.loads(get(v+"/0/zarr.json")); sh=np.array(m["shape"]); C=m["chunk_grid"]["configuration"]["chunk_shape"][0]; cd=m["codecs"][0]; ic=cd["configuration"]["chunk_shape"][0] if cd["name"]=="sharding_indexed" else C; N=C//ic
    q=json.dumps(m)[:3000]; q=q[q.find('"quality"'):][:14] if '"quality"' in q else "?"
    a=L[s]; c=a[:,:3]*128.+64
    if tr: R=Reg(f"reg/{tr}-transform.json"); y=(R.inv if mf else R.fwd)(c[:,::-1])[:,::-1]
    else: y=c*ul/uf
    ok=((y>0)&(y<sh)).all(1); y=y[ok]; h=1229/uf   # half a crop, voxels
    # chunks any crop centred in the cell reads: cell half .6 mm + 1.23 mm
    lo=np.maximum((y-h-600/uf)//ic,0).astype(int); hi=(np.minimum(y+h+600/uf,sh-1)//ic).astype(int); W=set()
    G=np.zeros((sh+ic-1)//ic,bool)
    for l,g in zip(lo,hi): G[l[0]:g[0]+1,l[1]:g[1]+1,l[2]:g[2]+1]=1
    K=np.argwhere(G); pick=K[r.permutation(len(K))[:48]]
    def one(k):
        i,j=k//N,k%N
        try:
            I=np.frombuffer(get(v+"/0/c/%d/%d/%d"%tuple(i),last=16*N**3+4)[:-4],"<u8").reshape(N,N,N,2)[tuple(j)]; return 0 if I[0]==2**64-1 else int(I[1])
        except TypeError: return 0
    with ThreadPoolExecutor(8) as e: b=np.mean(list(e.map(one,pick)))
    gb=b*len(K)/1e9; tot+=gb
    print(f"{s:7s} {v.split('/')[2][:34]:34s} {q:14s} labelled cells {len(a):6d}, in this scan {100*ok.mean():3.0f}% (ink {100*a[ok,4].sum()/max(a[:,4].sum(),1):3.0f}%); chunks of {ic}^3 {len(K):7d}, {b/1e3:6.1f} kB each: {gb:6.1f} GB",flush=True)
print("all %.0f GB"%tot)
