"""finefetch.py VOLUME PLACES.tsv [HALF (192)]: fetches (tools/volget.py) what train's 2.4 um crops can read round the placed cells: HALF voxels of the labels' scan about any place of a cell. With
--own CELLS.npy instead of PLACES: the labels' scan is level 2 of this one. Resumable: a chunk asked for again is fetched again, so once is meant."""
import sys, os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from volget import *
v=sys.argv[1]; own=sys.argv[2]=="--own"; f=sys.argv[3 if own else 2]; H=float(([*sys.argv,None])[4 if own else 3] or 192); V=Vol(v,0)
if own: K=np.load(f)[:,:3].astype(float); A=np.tile(np.c_[4*np.eye(3),np.full(3,1.5)],(len(K),1,1))
else: q=np.loadtxt(f,ndmin=2); K,A=q[:,:3],q[:,3:].reshape(-1,3,4)
want=set(); g=np.arange(-H-8,H+8+128,24.); g=np.stack(np.meshgrid(g,g,g,indexing="ij"),-1).reshape(-1,3); top=(np.array(V.shape)-1)//V.c
for k,a in zip(K,A):
    p=(g+k*128)@a[:,:3].T+a[:,3]; c=np.unique(np.floor(p/V.c).astype(np.int64)@np.array([1<<40,1<<20,1])) if (p>=0).all() else np.unique(np.floor(np.maximum(p,0)/V.c).astype(np.int64)@np.array([1<<40,1<<20,1])); want.update(c.tolist())
W=np.array(sorted(want)); W=np.c_[W>>40,W>>20&(1<<20)-1,W&(1<<20)-1]; W=W[(W<=top).all(1)]; t=time.time(); print(f"{len(K)} cells, {len(W)} chunks of 128",flush=True)
S={}
for c in W: S.setdefault(tuple(int(q) for q in c//V.N),[]).append(tuple(int(q) for q in c%V.N))
def shard(k):
    """the wanted chunks of a shard, those that lie close together in one request"""
    I=V.idx(k); n=0
    if I is None: return 0
    R=sorted((int(I[c][0]),int(I[c][1])) for c in S[k] if I[c][0]!=2**64-1 and (V.bar is None or k[0]*V.C+(c[0]+1)*V.c<=V.bar)); J=[]
    for a,m in R:
        if J and a-J[-1][1]<1<<16 and a+m-J[-1][0]<1<<25: J[-1][1]=max(J[-1][1],a+m)
        else: J.append([a,a+m])
    f=V.d+"/c/"+V.sep.join(map(str,k)); h=os.open(f,os.O_RDWR)
    for a,e in J: os.pwrite(h,get(V.p+"/c/"+V.sep.join(map(str,k)),a,e-a)[0],a)
    os.close(h); return len(R)
n=0
with ThreadPoolExecutor(int(os.environ.get("JOBS","24"))) as ex:
    for i,q in enumerate(ex.map(shard,S)):
        n+=q
        if i%200==199: print(f"{i+1} of {len(S)} shards, {GOT[0]/1e9:.1f} GB, {time.time()-t:.0f} s",flush=True)
print(n,"chunks,",end=" ")
print(f"{GOT[0]/1e9:.2f} GB, {time.time()-t:.0f} s; {V.d}; FINEFETCH DONE")
