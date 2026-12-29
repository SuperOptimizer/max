"""crustcut.py: the scan in layers parallel to a sheet, for whole places. Only the inner chunks near the sheet are read from the public scan; they are kept as small shards of the same format in $CRUSTCT, which nwc's box reads.
crustcut.py p3 NAME PLACES.json=WxH SEGDIR OUT.npy: a place of the unrolled PHerc. Paris 3 (for looking: nothing of it is trained on)
layers(): any sheet: nodes (rows, columns, zyx in voxels of the scan's finest level), the spacing in voxels, which way the written face looks"""
import sys,os,json,re,time,struct,threading,subprocess,urllib.request as u,numpy as np,scipy.ndimage as ndi
from concurrent.futures import ThreadPoolExecutor as TP
B="https://dl.ash2txt.org/community-uploads/forrest/volcomp/"; H=os.path.dirname(os.path.abspath(__file__)); CT=os.environ.get("CRUSTCT","crustct"); BOX=os.environ["BOX"]; P3="PHercParis3/volumes/20260427095331-2.400um-0.2m-78keV-masked.zarr"; DD=np.arange(-16,21,4); GOT=[0]; MU=threading.Lock()
T=np.zeros(256,np.uint32)
for i in range(256):
    c=i
    for _ in range(8): c=(c>>1)^(0x82F63B78 if c&1 else 0)
    T[i]=c
TL=[int(v) for v in T]
def crc(b):
    c=0xffffffff
    for x in b: c=TL[(c^x)&255]^(c>>8)
    return c^0xffffffff
def get(p,h=None):
    for t in range(12):
        try: b=u.urlopen(u.Request(B+p,headers={"User-Agent":"Mozilla/5.0",**({"Range":h} if h else {})}),timeout=60).read(); GOT[0]+=len(b); return b
        except u.HTTPError as e:
            if e.code==404: return None
        except Exception: pass
        time.sleep(min(30,.5+t))
    raise SystemExit("cannot read "+p)
class Scan:
    def __init__(s,v,lv=0):
        sys.path.insert(0,os.environ["MAXTOOLS"]); from reserved import table
        t=table(os.environ["MAXTOOLS"]+"/../data/reserved.tsv"); i=re.search(r"/(20\d{12})-",v)[1]
        if v==P3: s.bar=None
        elif i in t and v.startswith(t[i][0]+"/"): s.bar=None if t[i][1] is None else t[i][1]//2**lv
        else: raise SystemExit(v+" is not in data/reserved.tsv: not looked at")
        s.v=f"{v}/{lv}"; s.d=f"{CT}/{v.split('/')[-1]}/{lv}"; os.makedirs(s.d,exist_ok=True); m=get(s.v+"/zarr.json"); open(s.d+"/zarr.json","wb").write(m); m=json.loads(m); s.shape=np.array(m["shape"]); s.S=m["chunk_grid"]["configuration"]["chunk_shape"][0]; s.c=m["codecs"][0]["configuration"]["chunk_shape"][0]; s.n=s.S//s.c; s.idx={}
    def need(s,C):
        """C: inner chunks, by number along z y x"""
        C=C[((C>=0)&(C*s.c<s.shape)).all(1)]
        if s.bar is not None: C=C[(C[:,0]+1)*s.c<=s.bar]
        K={}
        for c in np.unique(C,axis=0): K.setdefault(tuple(int(v) for v in c//s.n),[]).append(tuple(int(v) for v in c%s.n))
        def one(k):
            f=f"{s.d}/c/%d/%d/%d"%k; n=s.n; old={}
            if os.path.exists(f):
                b=open(f,"rb").read(); I=np.frombuffer(b[-16*n**3-4:-4],"<u8").reshape(n,n,n,2); old={t:b[int(I[t][0]):int(I[t][0]+I[t][1])] for t in map(tuple,np.argwhere(I[...,0]!=2**64-1))}
            W=[c for c in K[k] if c not in old]
            if not W: return
            i=get(f"{s.v}/c/%d/%d/%d"%k,"bytes=-%d"%(16*n**3+4))
            if i is None: return
            J=np.frombuffer(i[:-4],"<u8").reshape(n,n,n,2); R=sorted((int(J[c][0]),int(J[c][1]),c) for c in W if J[c][0]!=2**64-1); g=[]
            for a,l,c in R:
                if g and a-g[-1][1]<40000: g[-1][1]=max(g[-1][1],a+l); g[-1][2].append((a,l,c))
                else: g.append([a,a+l,[(a,l,c)]])
            for a,e,L in g:
                b=get(f"{s.v}/c/%d/%d/%d"%k,f"bytes={a}-{e-1}"); assert len(b)==e-a
                for a1,l,c in L: old[c]=b[a1-a:a1-a+l]
            N=np.full((n,n,n,2),2**64-1,"<u8"); o=0; os.makedirs(os.path.dirname(f),exist_ok=True)
            with open(f+".part","wb") as F:
                for c,b in sorted(old.items()): F.write(b); N[c]=(o,len(b)); o+=len(b)
                x=N.tobytes(); F.write(x); F.write(struct.pack("<I",crc(x)))
            os.replace(f+".part",f)
        with TP(14) as p: list(p.map(one,sorted(K)))
    def box(s,lo,d):
        f=f"{CT}/{os.getpid()}-{threading.get_ident()}.raw"; a=np.maximum(lo,0); e=np.minimum(lo+d,s.shape); o=np.zeros(d,np.uint8)
        if (e<=a).any(): return o
        r=subprocess.run([BOX,s.d,*map(str,a),*map(str,e-a),f],capture_output=True,text=True)
        if r.returncode: raise SystemExit(r.stderr)
        o[tuple(slice(p,q) for p,q in zip(a-lo,e-lo))]=np.fromfile(f,np.uint8).reshape(e-a); os.unlink(f); return o
def smooth(p,s):
    """nodes smoothed over s nodes, their unit normals (down the rows x along the columns), where they are known"""
    ok=np.isfinite(p).all(-1); w=np.maximum(ndi.gaussian_filter(ok.astype(float),s),.02)[...,None]; e=np.stack([ndi.gaussian_filter(np.where(ok,np.nan_to_num(p[...,k]),0),s) for k in range(3)],-1)/w; n=np.cross(np.gradient(e,axis=0),np.gradient(e,axis=1)); return e,n/np.maximum(np.linalg.norm(n,axis=-1,keepdims=True),1e-9),ok
def layers(scan,p,step,sign,out,D=DD,s=1.2,tile=16):
    """u8 [layers, rows, columns] at 2 voxels a pixel; step: voxels between nodes, a multiple of 2"""
    U=int(step)//2; e,n,ok=smooth(p,s); n=n*sign; h,w=ok.shape; q=e[ok]; g=[]
    for a in (D[0],0,D[-1]):
        for z in np.ndindex(2,2,2): g.append(np.unique(np.floor((q+n[ok]*a+(np.array(z)*2-1)*(33+step/2))/scan.c).astype(int),axis=0))
    scan.need(np.unique(np.concatenate(g),axis=0)); print("read %.0f MB"%(GOT[0]/1e6),flush=True)
    L=np.lib.format.open_memmap(out,"w+",np.uint8,(len(D),h*U,w*U)); TT=[(y,x) for y in range(0,h,tile) for x in range(0,w,tile) if ok[y:y+tile+1,x:x+tile+1].any()]
    def one(t):
        y,x=t; a=min(tile,h-y); b=min(tile,w-x); yy,xx=np.meshgrid(y+(np.arange(a*2*U)+.5)/(2*U)-.5,x+(np.arange(b*2*U)+.5)/(2*U)-.5,indexing="ij"); f=lambda v,m:np.stack([ndi.map_coordinates(v[...,k],[yy,xx],order=1,mode="nearest") for k in range(3)],-1); P=f(e,0); N=f(n,0); k=ndi.map_coordinates(ok.astype(float),[yy,xx],order=1,mode="nearest")>.99
        if not k.any(): return
        E=np.concatenate([P[k]+N[k]*D[0],P[k]+N[k]*D[-1]]); lo=np.floor(E.min(0)).astype(int)-1; d=np.ceil(E.max(0)).astype(int)+2-lo
        if d.max()>1400: return   # (a tear)
        v=scan.box(lo,d).astype(np.float32)
        for i,z in enumerate(D): o=ndi.map_coordinates(v,(P+N*z-lo).transpose(2,0,1),order=1); o=np.where(k,np.maximum(o,1),0); m=k.reshape(a*U,2,b*U,2).all((1,3)); L[i,y*U:(y+a)*U,x*U:(x+b)*U]=np.where(m,o.reshape(a*U,2,b*U,2).mean((1,3)),0).round()
    with TP(5) as pl: list(pl.map(one,TT))
    L.flush(); print("LAYERS",out,L.shape,flush=True); return L
def p3nodes(seg,o0,nx,r0,ny):
    import tifffile; c=[]
    for s in range(o0//6675,(o0+nx-1)//6675+1): a=max(o0-s*6675,0); b=min(o0+nx-s*6675,6675); c.append(np.stack([tifffile.memmap(f"{seg}/strip-{s:03d}/{k}.tif")[r0:r0+ny,a:b] for k in "zyx"],-1))
    p=np.concatenate(c,1).astype(np.float64); p[(p<=0).any(-1)]=np.nan; s=o0//6675; mid=np.stack([tifffile.memmap(f"{seg}/strip-{s:03d}/{k}.tif")[r0:r0+ny:8,::8] for k in "zyx"],-1); mid=mid[(mid>0).all(-1)].mean(0); e,n,ok=smooth(p,1.2); return p,-np.sign(((e-mid)[...,1:]*n[...,1:]).sum(-1)[ok].mean())
if __name__=="__main__":
    _,_,name,pl,seg,out=sys.argv; f,s=pl.split("="); nx,ny=map(int,s.split("x")); e=[q for q in json.load(open(f))["places"] if q["name"]==name][0]; p,sg=p3nodes(seg,284097-e["column"],nx,e["row"],ny); t=time.time(); layers(Scan(P3),p,32,sg,out); print(name,"%.0f s"%(time.time()-t))
