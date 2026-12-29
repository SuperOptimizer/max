"""volget.py: boxes of a volume of dl.ash2txt.org/community-uploads/forrest/volcomp (Linux; sparse files): the inner chunks a box needs are fetched into local shards that hold the index and those chunks alone, so OUT/VOLUME.zarr/LEVEL is a
zarr nwc reads where it was asked for. An inner chunk that was not fetched does not decode: ask with the reader's margin (box and need do: nwc deblocks at q 8 and more, up to 32 voxels past a box). RESERVED.tsv is asked first:
no index, chunk or box at or above a scan's first barred z is ever requested, and a scan that is not listed is refused."""
import json, os, random, re, sys, time, urllib.request as u, numpy as np, subprocess, threading
from concurrent.futures import ThreadPoolExecutor
B="https://dl.ash2txt.org/community-uploads/forrest/volcomp/"; S3="https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"; H=os.path.dirname(os.path.abspath(__file__)); ROOT=os.environ.get("VOLGET","/root/fine"); BOX=H+"/../out/box"; MU=threading.Lock(); GOT=[0]
def get(p,a=None,n=None,last=None):   # ("s3:PHERC/volumes/..": the open bucket's packed copy, NAME-fast-q1-c64-v0.3.2.vcd3d.zarr, the raw scan voxel for voxel at a quarter of its bytes)
    h={"User-Agent":"Mozilla/5.0"}
    if last: h["Range"]="bytes=-%d"%last
    elif a is not None: h["Range"]="bytes=%d-%d"%(a,a+n-1)
    for k in range(16):   # (the server answers 429 to over some 64 requests at once: wait and ask again)
        try:
            r=u.urlopen(u.Request(S3+p[3:] if p[:3]=="s3:" else B+p,headers=h),timeout=60); b=r.read()
            if (n and len(b)!=n) or (last and len(b)!=last): raise OSError("short")
            GOT[0]+=len(b); return b,int((r.headers.get("Content-Range") or "/%d"%len(b)).split("/")[1])
        except u.HTTPError as e:
            if e.code==404 or e.code==403 and p[:3]=="s3:": return None,0
        except SystemExit: raise
        except Exception: pass
        time.sleep(min(60,1+2*k)*(.7+.6*random.random()))
    raise SystemExit("cannot read "+p)
class Vol:
    def __init__(s,v,lv):
        sys.path.insert(0,H); from reserved import table
        T=table(H+"/../data/reserved.tsv"); i=re.search(r"/(20\d{12})-",v)[1]
        if i not in T or not v.removeprefix("s3:").startswith(T[i][0]+"/"): raise SystemExit(f"volget: {v} is not in data/reserved.tsv: not looked at")
        s.bar=None if T[i][1] is None else T[i][1]//2**lv
        s.p=f"{v}/{lv}"; s.d=f"{ROOT}/{v.split('/')[-1]}/{lv}"; os.makedirs(s.d,exist_ok=True); m=get(s.p+"/zarr.json")[0]; open(s.d+"/zarr.json","wb").write(m); m=json.loads(m); s.shape=m["shape"]; s.C=m["chunk_grid"]["configuration"]["chunk_shape"][0]; s.c=m["codecs"][0]["configuration"]["chunk_shape"][0]; s.N=s.C//s.c; s.I={}; s.have=set(); s.sep=m["chunk_key_encoding"].get("configuration",{}).get("separator","/")
    def idx(s,k):
        with MU:
            if k in s.I: return s.I[k]
        b,n=get(s.p+"/c/"+s.sep.join(map(str,k)),last=16*s.N**3+4); I=None
        if b:
            f=s.d+"/c/"+s.sep.join(map(str,k)); os.makedirs(os.path.dirname(f),exist_ok=True); h=os.open(f,os.O_RDWR|os.O_CREAT); os.ftruncate(h,n); os.pwrite(h,b,n-len(b)); os.close(h); I=np.frombuffer(b[:-4],"<u8").reshape(s.N,s.N,s.N,2)
        with MU: s.I[k]=I
        return I
    def need(s,o,d):   # (box asks for 32 voxels more: nwc deblocks, it reads past the box)
        o=np.maximum(o,0); e=np.minimum(np.array(o)+d,s.shape)
        if s.bar is not None: e[0]=min(e[0],s.bar//s.c*s.c)   # (whole chunks below the bar)
        if (e<=o).any(): return
        for c in np.ndindex(*((e-1)//s.c-o//s.c+1)):
            c=tuple(int(v) for v in np.array(c)+o//s.c)
            with MU:
                if c in s.have: continue
            k=tuple(v//s.N for v in c); I=s.idx(k)
            if I is not None:
                a,n=(int(v) for v in I[tuple(v%s.N for v in c)])
                if a!=2**64-1:
                    b=get(s.p+"/c/"+s.sep.join(map(str,k)),a,n)[0]; h=os.open(s.d+"/c/"+s.sep.join(map(str,k)),os.O_RDWR); os.pwrite(h,b,a); os.close(h)
            with MU: s.have.add(c)
    def box(s,o,d):
        """u8 [d], zeros outside"""
        o=np.array(o,int); d=np.array(d,int); out=np.zeros(d,np.uint8); a=np.maximum(o,0); e=np.minimum(o+d,s.shape)
        if (e<=a).any(): return out
        s.need(np.maximum(a-32,0),e+32-np.maximum(a-32,0));  f=f"{ROOT}/{threading.get_ident()}.raw"; r=subprocess.run([BOX,s.d,*map(str,a),*map(str,e-a),f],capture_output=True,text=True)
        if r.returncode: raise SystemExit(r.stderr)
        out[tuple(slice(a[i]-o[i],e[i]-o[i]) for i in range(3))]=np.fromfile(f,np.uint8).reshape(e-a); os.unlink(f); return out
