"""fineq.py PACKED_VOLUME CELLS.npy Q OUT.zarr [LIMIT_CHUNKS]: a 2.4 um scan at another volcomp quality round labelled cells, made from the bucket's packed copy (`-fast-q1-c64-*.vcd3d.zarr`; equal to the plain volume in
every chunk compared, at a quarter of its size; --same N first compares N random chunks with the plain volume and stops if one differs). CELLS: z y x of cells of 128 of level 2; all chunks within one cell of them.
A shard at a time: its wanted parts fetched, out/recode, the parts deleted; at most 6 shards on disk. Resumable: a chunk that is there is not made again. The scan must be in data/reserved.tsv, nothing at or above its bar is asked for."""
import sys, os, shutil, subprocess, time, numpy as np; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import volget as G; from concurrent.futures import ThreadPoolExecutor
G.B="https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
v,cf,q,out=sys.argv[1:5]; lim=int(sys.argv[5]) if len(sys.argv)>5 and sys.argv[5].isdigit() else None; RC=os.path.join(G.H,"..","out","recode"); os.makedirs(out,exist_ok=True); V0=G.Vol(v,0); N2=1024//128
K=np.load(cf)[:,:3].astype(int); W=np.unique((K[:,None]+np.array(list(np.ndindex(3,3,3)))-1).reshape(-1,3),axis=0); g=np.array(list(np.ndindex(4,4,4))); C=(W[:,None]*4+g).reshape(-1,3); top=(np.array(V0.shape)-1)//128
C=C[((C>=0)&(C<=top)).all(1)]; C=C if V0.bar is None else C[(C[:,0]+1)*128<=V0.bar]
if "--same" in sys.argv:
    n=int(sys.argv[sys.argv.index("--same")+1])
    def same(c):
        b=G.get(v.split("-fast-q1")[0]+".zarr/0/%d/%d/%d"%tuple(c))[0]
        return None if b is None else (np.frombuffer(b,np.uint8).reshape(128,128,128)==V0.box(c*128,(128,)*3)).all()
    with ThreadPoolExecutor(16) as ex: E=[e for e in ex.map(same,C[np.random.default_rng(5).permutation(len(C))[:n]]) if e is not None]
    if not all(E): raise SystemExit(f"fineq: {E.count(False)} of {len(E)} chunks differ from the plain volume")
    print(len(E),"random chunks equal the plain volume's",flush=True)
S={}
for c in C[:lim]: S.setdefault(tuple(int(x) for x in c//N2),[]).append(tuple(int(x) for x in c))
print(f"{len(K)} cells, {sum(map(len,S.values()))} chunks of 128 in {len(S)} shards",flush=True); t0=time.time()
def shard(k):
    todo=[c for c in S[k] if not os.path.exists(out+"/c/%d/%d/%d"%c)]
    if not todo: return "there"
    V=object.__new__(G.Vol); V.__dict__.update(V0.__dict__); V.I={}; V.have=set(); V.d=f"{G.ROOT}/fineq-{os.getpid()}/%d-%d-%d"%k; os.makedirs(V.d); shutil.copy(V0.d+"/zarr.json",V.d+"/zarr.json"); I=V.idx(k)
    if I is None: shutil.rmtree(V.d); return "empty"
    R=sorted({(int(I[i][0]),int(I[i][1])) for c in todo for j in np.ndindex(2,2,2) for i in [tuple(2*(c[a]%N2)+j[a] for a in range(3))] if I[i][0]!=2**64-1}); J=[]
    for a,m in R:
        if J and a-J[-1][1]<1<<16 and a+m-J[-1][0]<1<<25: J[-1][1]=max(J[-1][1],a+m)
        else: J.append([a,a+m])
    h=os.open(V.d+"/c/"+V.sep.join(map(str,k)),os.O_RDWR)
    for a,e in J: os.pwrite(h,G.get(V.p+"/c/"+V.sep.join(map(str,k)),a,e-a)[0],a)
    os.close(h); r=subprocess.run([RC,V.d,q,out,os.environ.get("THREADS","8")],input="".join("%d %d %d\n"%c for c in todo),capture_output=True,text=True); shutil.rmtree(V.d)
    if r.returncode: raise SystemExit(f"fineq: shard {k}: {r.stdout[-300:]} {r.stderr[-300:]}")
    return r.stdout.strip().split("\n")[-1]
with ThreadPoolExecutor(int(os.environ.get("JOBS","6"))) as ex:
    for i,r in enumerate(ex.map(shard,S)):
        if i<2 or i%20==19: print(f"{i+1} of {len(S)}: {r}; {G.GOT[0]/1e9:.1f} GB, {time.time()-t0:.0f} s",flush=True)
print("FINEQ DONE")
