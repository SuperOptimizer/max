"""evict.py ALL.tsv KEEP.lst[,..] PAST.lst[,..] SCAN ..: room on the disk of a long run: of scans kept as a file a chunk (the open bucket's, 2 MB each) the chunks go that no crop of KEEP (the part that trains, the next one if drawn) and no piece of ALL.tsv that lies wholly on the disk and was never in PAST needs. Their lines leave SCAN.done, so fetch.py gets them again if ever asked, and athand.py knows. DO=1: really; else it only says what it would free"""
import sys,os,glob,numpy as np
S="/root/scans"; allt,keep,past=sys.argv[1:4]; DO="DO" in os.environ; seen=set(); K=[]
for f in past.split(","): seen|={l.rstrip("\n") for l in open(f)}
for f in keep.split(","): K+=[l.rstrip("\n") for l in open(f)]
L=[l.rstrip("\n").split("\t")[4] for l in open(allt)]
for s in sys.argv[4:]:
    d,=[x for x in glob.glob(f"{S}/{s}*.zarr")]; done=d+".done"; a=np.unique(np.loadtxt(done,np.int32,ndmin=2),axis=0); g=np.zeros(a.max(0)+2,bool); g[tuple(a.T)]=True; need=np.zeros_like(g); t="/scans/"+s; n=[0,0,0]
    def box(l): w=l.split(); p=np.array(w[:3],int); k=int(w[3]); return tuple(slice(int(x),int(y)) for x,y in zip(np.maximum(p-32,0)//128,(p+k+31)//128+1))
    for l in K:
        if t in l: need[box(l)]=True; n[0]+=1
    for l in L:
        if t not in l: continue
        b=box(l); v=g[b]
        if v.size and all(x.stop<=y for x,y in zip(b,g.shape)) and v.all():
            if l in seen: n[2]+=1
            else: need[b]=True; n[1]+=1
    go=a[~need[tuple(a.T)]]; F=[f for c in go.tolist() if os.path.exists(f:=f"{d}/0/{c[0]}/{c[1]}/{c[2]}")]; by=sum(os.path.getsize(f) for f in F)
    print(f"{s}: {n[0]} crops of the lists, {n[1]} pieces at hand never seen, {n[2]} seen; {len(go)} of {len(a)} chunks go, {by/1e9:.1f} GB",flush=True)
    if DO:
        st=a[need[tuple(a.T)]]; open(done+".t","w").writelines("%d %d %d\n"%tuple(c) for c in st.tolist()); os.replace(done+".t",done)
        for f in F: os.remove(f)
