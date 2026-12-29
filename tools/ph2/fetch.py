"""fetch.py LIST.tsv [JOBS]: (Linux) the chunks need.py lists: a line each, scan (SCAN@2: its level 2), file of chunks (z y x of 128^3 of that level). Scans of dl.ash2txt (volcomp) into local shards that hold what was asked for (tools/volget.py), "aws:" scans, plain
zarrs of the open bucket, as they are; into $VOLGET. data/reserved.tsv is asked first: a scan that is not there is refused, and no chunk that reaches its first barred z is requested. Safe to run again: what a done file names is not fetched twice"""
import sys,os,re,time,json,numpy as np,urllib.request as u; H=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,H+"/..")
from concurrent.futures import ThreadPoolExecutor
import volget as V; from reserved import table
GAP=int(os.environ.get("GAP","4000000")); T=table(H+"/../../data/reserved.tsv"); JOBS=int(sys.argv[2]) if len(sys.argv)>2 else 48; t0=time.time(); AW="https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"; G=[0,0]
def aget(p):
    for k in range(7):
        try: b=u.urlopen(p,timeout=60).read(); G[0]+=len(b); return b
        except u.HTTPError as e:
            if e.code in (403,404): return None
        except Exception: pass
        time.sleep(1+2*k)
    raise SystemExit("cannot read "+p)
for l in open(sys.argv[1]):
    scan,f=l.split(); scan,_,lv=scan.partition("@"); lv=int(lv or 0); n=scan.split("/")[-1]; K=np.loadtxt(f,int,ndmin=2); done=f"{V.ROOT}/{n}.{lv}.done" if lv else f"{V.ROOT}/{n}.done"; i=re.search(r"/(20\d{12})-",scan)[1]; t1=time.time(); g0=V.GOT[0]+G[0]
    if i not in T: raise SystemExit(f"fetch: {scan} is not in data/reserved.tsv")
    if os.path.exists(done): S=set(map(tuple,np.loadtxt(done,int,ndmin=2).tolist())); K=np.array([k for k in K.tolist() if tuple(k) not in S],int).reshape(-1,3)
    bar=T[i][1]; K=K if bar is None else K[((K[:,0]+1)*128<<lv)<=bar]
    if not len(K): print(scan,"nothing to fetch"); continue
    if scan.startswith("aws:"):
        assert not lv
        d=f"{V.ROOT}/{n}/0"; os.makedirs(d,exist_ok=True); m=aget(AW+scan[4:]+"/0/.zarray"); open(d+"/.zarray","wb").write(m); m=json.loads(m); assert m["chunks"]==[128]*3 and m["dimension_separator"]=="/" and m["compressor"] is None; top=(np.array(m["shape"])+127)//128; K=K[(K<top).all(1)]
        def one(k):
            p="%d/%d/%d"%tuple(k); b=aget(AW+scan[4:]+"/0/"+p)
            if b is None: return 0
            if len(b)!=128**3: raise SystemExit("short chunk "+p)
            if not b.strip(b"\0"): return 0
            os.makedirs(f"{d}/{k[0]}/{k[1]}",exist_ok=True); open(f"{d}/{p}.part","wb").write(b); os.replace(f"{d}/{p}.part",f"{d}/{p}"); return 1
        with ThreadPoolExecutor(JOBS) as ex: got=sum(ex.map(one,K))
    else:
        v=V.Vol(scan,lv); F=128//v.c; assert F*v.c==128; K=K[(K*128<np.array(v.shape)).all(1)]; S={}   # ("s3:" scans, the bucket's packed copies, have inner chunks of 64^3: eight to one of the list's)
        for c in (K[:,None]*F+np.array(list(np.ndindex(F,F,F)))[None]).reshape(-1,3).tolist():
            if all(q*v.c<n for q,n in zip(c,v.shape)): S.setdefault(tuple(q//v.N for q in c),[]).append(tuple(q%v.N for q in c))
        def shard(k):
            I=v.idx(k)
            if I is None: return 0
            R=sorted((int(I[c][0]),int(I[c][1])) for c in S[k] if I[c][0]!=2**64-1); J=[]
            for a,m in R:
                if J and a-J[-1][1]<GAP and a+m-J[-1][0]<1<<26: J[-1][1]=max(J[-1][1],a+m); J[-1][2].append((a,m))
                else: J.append([a,a+m,[(a,m)]])
            h=os.open(v.d+"/c/"+v.sep.join(map(str,k)),os.O_RDWR)
            for a,e,q in J:   # (a request takes a second whatever its size: what lies between is read along, and not kept)
                b=memoryview(V.get(v.p+"/c/"+v.sep.join(map(str,k)),a,e-a)[0])
                for o,m in q: os.pwrite(h,b[o-a:o-a+m],o)
            os.close(h); return len(R)
        with ThreadPoolExecutor(JOBS) as ex: got=sum(ex.map(shard,S))
    open(done,"a").write("".join("%d %d %d\n"%tuple(k) for k in K.tolist())); g=(V.GOT[0]+G[0]-g0)/1e9; print(f"{n}: {got} of {len(K)*(1 if scan.startswith("aws:") else F**3)} chunks hold scan, {g:.2f} GB in {time.time()-t1:.0f} s",flush=True)
print(f"{(V.GOT[0]+G[0])/1e9:.1f} GB, {time.time()-t0:.0f} s; FETCHDONE")
