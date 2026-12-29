"""feed.py LIST.lst FED RUN [AHEAD 200]: (Linux) reads scans and labels ahead of first24 --feed FED. The windows of LIST in its order: as soon as all chunks of a window are at hand, its line's number is written to FED (u32), and ~0 after the last
The chunks go into the sparse local shards that nwc reads (volget.py's form); what the lists after this one (REST: files, by commas) and the rest of this one do not need again is dropped when the net is 300 windows past it (a crash goes back 250 at most), so the disk holds what lies between
A chunk that does not come in TRIES (5) tries, or that the server says is not there though the labels know papyrus in it, puts its window off to the end of the list, where it is tried again; what fails there too goes to FED.failed, a line each, and never to the net as blank
FED, or the file OLD if one is named, may hold windows from before: the first FROM (0) of them are trained and stay, those after it are given again in the same order as soon as their chunks are here (a run that goes on elsewhere; a second arm that shall see what the first one saw), then the others follow. RUN: the trainer's folder (RUN/at says how far it is; remove it before a new list). REMOTE: a line a scan or label volume, "LOCAL/LEVEL URL/LEVEL" (what is not named lies here whole: hand labels, fragments); URLs: ash2txt's or the bucket's shards, "plain:URL" for zarr v2 chunks as files
COUNTS: DIR of passes.py's NAME.npz of label volumes. SCANS/*.done (fetch.py's: the looks' chunks) are at hand and are never dropped. HAVE (a file): what lies here, for the next eighth. A line every 60 s: how far, how far ahead, MB/s, what waits"""
import sys,os,re,json,time,struct,threading,ctypes,glob,collections,random,http.client,urllib.parse,numpy as np
from concurrent.futures import ThreadPoolExecutor
MU=threading.Lock(); TL=threading.local(); GOT=[0,0]; TRIES=int(os.environ.get("TRIES","5")); GAP=int(os.environ.get("GAP","700000")); C=128
class Missing(Exception): pass
def get(url,rng=None,n=None):
    """bytes, or None where the server says there is no such file (asked twice)"""
    x=urllib.parse.urlsplit(url); gone=bad=busy=0; h={"User-Agent":"curl/8"}
    if rng: h["Range"]="bytes="+rng
    while True:
        c=getattr(TL,"c",None)
        try:
            if c is None or TL.h!=x.netloc: c=TL.c=http.client.HTTPSConnection(x.netloc,timeout=40); TL.h=x.netloc
            c.request("GET",x.path+("?"+x.query if x.query else ""),headers=h); r=c.getresponse(); b=r.read(); s=r.status
            if s in (200,206) and (n is None or len(b)==n) and not (rng and s==200):
                with MU: GOT[0]+=len(b); GOT[1]+=1
                return b,r.headers.get("Content-Range")
            if s==404 or (s==403 and "amazonaws" in x.netloc):
                gone+=1
                if gone==2: return None,None
            elif s in (429,503) and busy<20: busy+=1; time.sleep(min(20,1+busy)*(.5+random.random())); continue
            else: bad+=1
        except (OSError,http.client.HTTPException):
            bad+=1
            try: c and c.close()
            finally: TL.c=None
        if bad>=TRIES: raise Missing(url)
        time.sleep((.5+2*bad)*(.5+random.random()))
libc=ctypes.CDLL(None,use_errno=True) if os.name=="posix" else None
class Arr:
    """a remote array and its local copy"""
    def __init__(s,loc,url):
        s.loc=loc; s.plain=url.startswith("plain:"); s.url=url.removeprefix("plain:"); os.makedirs(loc,exist_ok=True); f=loc+("/.zarray" if s.plain else "/zarr.json")
        if not os.path.exists(f):
            b=get(s.url+"/"+os.path.basename(f))[0]
            if b is None: raise SystemExit("feed: no such array "+re.sub(r"\?.*","",s.url))
            open(f+".t","wb").write(b); os.replace(f+".t",f)
        m=json.load(open(f)); s.shape=np.array(m["shape"]); s.ix={}; s.lk=collections.defaultdict(threading.Lock); s.pap=None
        if s.plain: s.c=m["chunks"][0]; s.sep=m.get("dimension_separator","."); assert s.c==C
        else: s.S=m["chunk_grid"]["configuration"]["chunk_shape"][0]; s.c=m["codecs"][0]["configuration"]["chunk_shape"][0]; s.N=s.S//s.c; s.sep=m["chunk_key_encoding"].get("configuration",{}).get("separator","/")
        s.F=C//s.c; assert s.F*s.c==C
    def shard(s,k): return f"{s.loc}/c/"+s.sep.join(map(str,k))
    def index(s,k):
        """offsets and lengths of a shard's chunks, None where the shard does not exist; the local file is made, whole index and no chunk"""
        with s.lk[k]:
            if k in s.ix: return s.ix[k]
            z=16*s.N**3+4; b,cr=get(s.url+"/c/"+s.sep.join(map(str,k)),f"-{z}",z); I=None
            if b:
                f=s.shard(k); os.makedirs(os.path.dirname(f),exist_ok=True); h=os.open(f,os.O_RDWR|os.O_CREAT); n=int(cr.split("/")[1])
                if os.fstat(h).st_size!=n: os.ftruncate(h,n)
                os.pwrite(h,b,n-z); os.close(h); I=np.frombuffer(b[:-4],"<u8").reshape(s.N,s.N,s.N,2).astype("i8")
            s.ix[k]=I; return I
    def parts(s,q):
        """the inner chunks (shard, place) of a chunk of 128^3"""
        for d in np.ndindex(s.F,s.F,s.F):
            c=[int(a)*s.F+e for a,e in zip(q,d)]
            if all(a*s.c<n for a,n in zip(c,s.shape)): yield tuple(a//s.N for a in c),tuple(a%s.N for a in c)
    def absent(s,q):
        if s.pap is not None and tuple(q) in s.pap: raise Missing(f"chunk {q} of {s.loc}: not on the server, but the labels know papyrus there")
    def fetch(s,Q):
        """chunks of 128^3, all of one shard"""
        if s.plain:
            for q in Q:
                f=f"{s.loc}/"+s.sep.join(map(str,q)); b=get(s.url+"/"+s.sep.join(map(str,q)))[0]
                if b is None: s.absent(q); continue
                os.makedirs(os.path.dirname(f),exist_ok=True); open(f+".t","wb").write(b); os.replace(f+".t",f)
            return
        W=collections.defaultdict(list)
        for q in Q:
            P=list(s.parts(q)); n=0
            for k,p in P:
                I=s.index(k)
                if I is not None and I[p][0]!=-1: W[k].append((int(I[p][0]),int(I[p][1]))); n+=1
            if P and not n: s.absent(q)
        for k,R in W.items():
            J=[]
            for a,m in sorted(set(R)):
                if J and a-J[-1][1]<GAP: J[-1][1]=max(J[-1][1],a+m); J[-1][2].append((a,m))
                else: J.append([a,a+m,[(a,m)]])
            h=os.open(s.shard(k),os.O_RDWR)
            try:
                for a,e,q in J:
                    b=get(s.url+"/c/"+s.sep.join(map(str,k)),f"{a}-{e-1}",e-a)[0]
                    if b is None: raise Missing(s.shard(k))
                    for o,m in q: os.pwrite(h,memoryview(b)[o-a:o-a+m],o)
            finally: os.close(h)
    def drop(s,q):
        if s.plain:
            f=f"{s.loc}/"+s.sep.join(map(str,q)); os.path.exists(f) and os.remove(f); return
        for k,p in s.parts(q):
            I=s.index(k)   # (asked for again where a feeder before this one read it)
            if I is None or I[p][0]==-1: continue
            a,n=int(I[p][0]),int(I[p][1]); a0,a1=-(-a//4096)*4096,(a+n)//4096*4096   # (whole pages only: a neighbour's bytes share the ends)
            if a1>a0:
                h=os.open(s.shard(k),os.O_RDWR); r=libc.fallocate(h,3,ctypes.c_long(a0),ctypes.c_long(a1-a0)); os.close(h)
                if r: raise SystemExit("feed: this disk cannot give parts of a file back (fallocate): "+os.strerror(ctypes.get_errno()))
def needs(l,A):
    """(array, chunk) of all that first24 can read for a window: its block in the scan, and that block through the matrix in the labels"""
    v=l.split(); o=np.array(v[:3],float); d=float(v[3]); out=[]
    if v[4] in A: out.append((v[4],o,o+d))
    if len(v)==20 and v[7] in A: M=np.array(v[8:],float).reshape(3,4); p=M[:,:3]*o; q=p+M[:,:3]*d; e=32*(1-abs(M[:,:3]).sum(1).min()); out.append((v[7],M[:,3]+np.minimum(p,q).sum(1)-e,M[:,3]+np.maximum(p,q).sum(1)+e))   # (nwc's first read of an array reaches 31 voxels past a box; the block's own rim of 32 is that wide only where scan and labels have one grid)
    for a,lo,hi in out:
        n=A[a].shape; lo=np.maximum(np.floor(lo),0).astype(int); hi=np.minimum(np.ceil(hi).astype(int),n)-1
        for z in range(lo[0]//C,hi[0]//C+1):
            for y in range(lo[1]//C,hi[1]//C+1):
                for x in range(lo[2]//C,hi[2]//C+1): yield a,(z,y,x)
def main(lst,fed,run,ahead=200):
    t0=time.time(); L=[l for l in open(lst).read().splitlines() if l]; REST=[l for f in os.environ.get("REST","").split(",") if f for l in open(f).read().splitlines() if l]
    U=dict(l.split() for l in open(os.environ["REMOTE"]) if l.strip()); use={v for l in L+REST for v in (l.split()[4],l.split()[7] if len(l.split())==20 else "")}; A={k:Arr(k,u) for k,u in U.items() if k in use}
    for l in L:
        for v in (l.split()[4],l.split()[7]) if len(l.split())==20 else (l.split()[4],):
            if v not in A and not any(os.path.exists(v+x) for x in ("/.zarray","/zarr.json")): raise SystemExit("feed: neither here nor in REMOTE: "+v)
    PAP={}   # (papyrus known in a hundredth of a chunk: the scan must have it, and the labels)
    for l in L+REST:
        v=l.split()
        if len(v)<20 or " ".join(v[8:])!="1 0 0 0 0 1 0 0 0 0 1 0": continue
        if v[7] not in PAP:
            f=os.path.join(os.environ.get("COUNTS","-"),re.search(r"([^/]+)\.zarr",v[7])[1]+".npz"); PAP[v[7]]=None
            if os.path.exists(f): z=np.load(f); PAP[v[7]]={tuple(q) for q,n in zip(z["k"].tolist(),z["n"]) if n[0].sum()>20000}
        for k in (v[4],v[7]):
            if k in A and PAP[v[7]]: A[k].pap=PAP[v[7]]
    N=[list(needs(l,A)) for l in L]; last={}   # a chunk's last window: of this list, or inf where a later list wants it
    for i,n in enumerate(N):
        for c in n: last[c]=i
    for l in REST:
        for c in needs(l,A): last[c]=float("inf")
    have,stay=set(),set(); hf=os.environ.get("HAVE",fed+".have")
    for k,a in A.items():
        d,lv=os.path.split(k); f=d+(f".{lv}.done" if lv!="0" else ".done")
        if os.path.exists(f): stay|={(k,tuple(q)) for q in np.loadtxt(f,int,ndmin=2).tolist()}
    if os.path.exists(hf):
        for l in open(hf):
            s,k,*q=l.split(); c=(k,tuple(map(int,q))); have.add(c) if s=="+" else have.discard(c)
    log=open(hf,"a"); of=os.environ.get("OLD") or fed; old=np.fromfile(of,"<u4").tolist() if os.path.exists(of) else []; R=int(os.environ.get("FROM","0"))
    if old and old[-1]==0xffffffff: old.pop()
    assert len(old)>=R and len(set(old))==len(old) and max(old,default=0)<len(L),"FED is not of this list, or shorter than FROM"
    q=set(old); O=old[R:]+[i for i in range(len(L)) if i not in q]; old=old[:R]; np.array(old,"<u4").tofile(fed+".t"); os.replace(fed+".t",fed); out=open(fed,"ab"); done=R; print(f"feed: {len(L)} windows, {done} from before; {len(A)} arrays from afar, {len(have)} chunks here, {len(stay)} stay; {len(last)} chunks to read in this list",flush=True)
    def note(s,c): log.write(f"{s} {c[0]} {' '.join(map(str,c[1]))}\n")
    def pos():
        try: return max(int(open(run+"/at").read().split()[0]),R)
        except (OSError,ValueError,IndexError): return R
    ex=ThreadPoolExecutor(int(os.environ.get("JOBS","48"))); fut={}; when=collections.deque(); late=[]; failed=[]; order=list(old)
    def ask(i):
        """what window i lacks, sent off by shards"""
        G=collections.defaultdict(list); w=set()
        for c in N[i]:
            if c in have or c in stay: continue
            if c not in fut: a=A[c[0]]; G[(c[0],tuple(q*C//(a.S if not a.plain else C) for q in c[1]))].append(c)
            else: w.add(fut[c])
        for (k,_),cs in G.items():
            f=ex.submit(A[k].fetch,[c[1] for c in cs]); f.cs=cs; w.add(f)
            for c in cs: fut[c]=f
        return w
    tl=[time.time(),0]; gone=0
    def emit(i):
        nonlocal done
        order.append(i); done+=1; out.write(struct.pack("<I",i)); log.flush(); out.flush()
    def settle(w):
        """True when all of them came"""
        ok=True
        for f in w:
            e=f.exception()
            for c in f.cs:
                if fut.get(c) is f:
                    del fut[c]
                    if e is None: have.add(c); note("+",c)
            if isinstance(e,Missing): ok=False; print("feed: did not come:",re.sub(r"\?.*","",str(e))[-160:],flush=True)
            elif e is not None: raise e
        return ok
    sw=0; left=collections.Counter(c for n in N for c in n)
    def sweep():
        """drops what no window needs any more, 300 behind the net"""
        nonlocal gone,sw
        p=min(pos()-300,done)
        while sw<p:
            i=order[sw]; sw+=1
            for c in N[i]:
                left[c]-=1
                if left[c]<=0 and last[c]!=float("inf") and c in have and c not in stay: note("-",c); log.flush(); A[c[0]].drop(c[1]); have.discard(c); gone+=1
    for rnd in range(2):
        todo=collections.deque(O if rnd==0 else late); when.clear()
        while todo or when:
            while todo and len(when)<ahead and len(when)+done-pos()<ahead: i=todo.popleft(); when.append((i,ask(i)))
            sweep()
            if time.time()-tl[0]>60: g=GOT[0]/1e6; print("%s fed %d, the net at %d, %d on their way; %.1f MB/s, %.1f GB in all, %d chunks here, %d dropped, %d put off"%(time.strftime("%H:%M:%S",time.gmtime()),done,pos(),len(when),(g-tl[1])/(time.time()-tl[0]),g/1e3,len(have),gone,len(late)+len(failed)),flush=True); tl[:]=[time.time(),g]
            if not when or not all(f.done() for f in when[0][1]): time.sleep(.02); continue
            i,w=when.popleft()
            if settle(w) and all(c in have or c in stay for c in N[i]): emit(i)
            elif rnd==0: late.append(i)
            else: failed.append(i)
        if not late: break
        if rnd==0: print("feed: tries again",len(late),"windows put off",flush=True); time.sleep(5)
    for i in failed: open(fed+".failed","a").write(L[i]+"\n")
    out.write(struct.pack("<I",0xffffffff)); out.close(); log.close(); print("FEEDDONE",done,"windows,",len(failed),"never came; %.1f GB in %.0f s"%(GOT[0]/1e9,time.time()-t0),flush=True); ex.shutdown()
if __name__=="__main__": main(*sys.argv[1:4],*map(int,sys.argv[4:5]))
