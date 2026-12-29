"""evict3.py ALL.tsv KEEP.lst[,..] PAST.lst[,..] JUDGES.lst[,..] SCAN ..: evict.py for scans kept as shards of 1024^3 with volcomp's chunks of 128^3 at their own places (fetch.py): room on the disk of a long run. A chunk goes if no crop of KEEP or of JUDGES and no piece of ALL.tsv that lies wholly on the disk and was never in PAST needs it: its bytes are punched out of the shard, its line leaves SCAN.done, so fetch.py gets it again if it is ever asked for and havit.py knows. Not while a fetch of the same scan runs. DO=1: really; else it only says what it would free"""
import sys,os,glob,ctypes,numpy as np
S="/root/scans"; allt,keep,past,judges=sys.argv[1:5]; DO="DO" in os.environ; seen=set(); K=[]; C=ctypes.CDLL(None,use_errno=True); C.fallocate.argtypes=[ctypes.c_int,ctypes.c_int,ctypes.c_long,ctypes.c_long]
for f in past.split(","): seen|={l.rstrip("\n") for l in open(f)}
for f in keep.split(",")+[x for x in judges.split(",") if x]: K+=[l.rstrip("\n") for l in open(f)]
L=[l.rstrip("\n").split("\t")[4] for l in open(allt)]; N=8
for s in sys.argv[5:]:
    d,=[x for x in glob.glob(f"{S}/{s}*.zarr")]; done=d+".done"; a=np.unique(np.loadtxt(done,np.int32,ndmin=2),axis=0); g=np.zeros(a.max(0)+3,bool); g[tuple(a.T)]=True; need=np.zeros_like(g); t="/scans/"+s; n=[0,0,0]
    def box(l): w=l.split(); p=np.array(w[:3],int); k=int(w[3]); return tuple(slice(int(x),int(y)) for x,y in zip(np.maximum(p-32,0)//128,(p+k+31)//128+1))
    for l in K:
        if t in l: need[box(l)]=True; n[0]+=1
    for l in L:
        if t not in l: continue
        b=box(l); v=g[b]
        if v.size and all(x.stop<=y for x,y in zip(b,g.shape)) and v.all():
            if l in seen: n[2]+=1
            else: need[b]=True; n[1]+=1
    go=a[~need[tuple(a.T)]]; o=np.lexsort(((go%N)[:,2],(go//N)[:,2],(go//N)[:,1],(go//N)[:,0])); go=go[o]; u,i=np.unique(go//N,axis=0,return_index=True); by=q=0
    if DO:   # (the list first: a chunk that is gone must never be thought to be there)
        st=a[need[tuple(a.T)]]; open(done+".t","w").writelines("%d %d %d\n"%tuple(c) for c in st.tolist()); os.replace(done+".t",done)
    for k,G in zip(u.tolist(),np.split(go,i[1:])):
        p=f"{d}/0/c/{k[0]}/{k[1]}/{k[2]}"
        if not os.path.exists(p): continue
        h=os.open(p,os.O_RDWR if DO else os.O_RDONLY); z=os.fstat(h).st_size; I=np.frombuffer(os.pread(h,N**3*16,z-4-N**3*16),"<u8").reshape(N**3,2); r=G%N
        for x in (r[:,0]*N+r[:,1])*N+r[:,2]:
            f,m=int(I[x,0]),int(I[x,1])
            if f==2**64-1: continue
            assert f+m<=z-4-N**3*16,(p,x,f,m); by+=m; q+=1
            if DO and C.fallocate(h,3,f,m): raise OSError(ctypes.get_errno(),"punch",p)   # FALLOC_FL_KEEP_SIZE | FALLOC_FL_PUNCH_HOLE
        os.close(h)
    print(f"{s}: {n[0]} crops of the lists, {n[1]} pieces at hand never seen, {n[2]} seen; {len(go)} of {len(a)} chunks go, {q} hold scan, {by/1e9:.1f} GB",flush=True)
