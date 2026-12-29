"""labneed.py LIST.lst..: what of the label volumes and maps a list's crops read: chunks of 128^3 (zarr v2, "z.y.x" or "z/y/x") and their bytes on disk, by folder, beside the whole volumes. A crop reads its block in the labels' voxels, 2 voxels of margin round it. --files OUT: the chunks' paths and each volume's .zarray and .zattrs, one a line (tools/rent/tars.py packs them)"""
import sys,os,json,collections,itertools,numpy as np
a=sys.argv[1:]; out=a[a.index("--files")+1] if "--files" in a else None; F=[x for i,x in enumerate(a) if x!="--files" and (i==0 or a[i-1]!="--files")]; N=collections.defaultdict(set); M={}
def meta(v):
    if v not in M: j=json.load(open(v+"/.zarray")) if os.path.exists(v+"/.zarray") else None; M[v]=(np.array(j["shape"]),np.array(j["chunks"]),j.get("dimension_separator",".")) if j else None
    return M[v]
for f in F:
    for l in open(f):
        t=l.split(); v=t[7] if len(t)>=20 else t[5]; m=meta(v)
        if m is None: N[v]; continue
        p=np.array(t[:3],float); d=int(t[3]); c=np.array(list(itertools.product(*[(x,x+d) for x in p]))); 
        if len(t)>=20: A=np.array(t[8:20],float).reshape(3,4); c=c@A[:,:3].T+A[:,3]
        lo=np.maximum(np.floor(c.min(0)-2),0)//m[1]; hi=np.minimum(np.ceil(c.max(0)+2),m[0]-1)//m[1]
        for k in itertools.product(*[range(int(x),int(y)+1) for x,y in zip(lo,hi)]): N[v].add(k)
T=collections.defaultdict(lambda:[0,0,0]); o=open(out,"w") if out else None
for v,K in N.items():
    if M[v] is None: print("no .zarray:",v); continue
    s=M[v][2]; g=os.path.dirname(v)
    if o: o.writelines(v+"/"+x+"\n" for x in (".zarray",".zattrs") if os.path.exists(v+"/"+x))   # (without .zarray the volume cannot be opened elsewhere)
    for k in K:
        f=v+"/"+s.join(map(str,k))
        try: b=os.path.getsize(f)
        except OSError: continue
        T[g][0]+=1; T[g][1]+=b; T[g][2]+=(b+4095)//4096*4096
        if o: o.write(f+"\n")
for g,(n,b,d) in sorted(T.items()): print("%-28s %8d chunks %8.2f GB"%(g,n,b/1e9))
print("in all %d chunks, %.2f GB (%.2f on disk) of %d volumes"%(sum(x[0] for x in T.values()),sum(x[1] for x in T.values())/1e9,sum(x[2] for x in T.values())/1e9,len(N)))
