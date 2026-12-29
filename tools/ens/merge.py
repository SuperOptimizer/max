"""merge.py FROM TO [SCAN ..]: chunks that fetch.py brought into the wrong folder (VOLGET not set) go into the right one: a file a chunk: moved; shards (sparse, zarr v3): moved whole where there is none, else each chunk's bytes are copied to their place and read back; then SCAN.done grows and the source goes"""
import sys,os,glob,json,numpy as np
A,B=sys.argv[1:3]
for f in sorted(glob.glob(A+"/*.done")):
    n=os.path.basename(f)[:-5]
    if len(sys.argv)>3 and n[:14] not in sys.argv[3:]: continue
    a,b=f"{A}/{n}/0",f"{B}/{n}/0"; K=np.loadtxt(f,int,ndmin=2); old=set(map(tuple,np.loadtxt(f"{B}/{n}.done",int,ndmin=2).tolist())) if os.path.exists(f"{B}/{n}.done") else set(); mv=cp=no=0; assert os.path.isdir(b),b
    if os.path.exists(a+"/.zarray"):
        assert open(a+"/.zarray").read()==open(b+"/.zarray").read()
        for k in K.tolist():
            p="/%d/%d/%d"%tuple(k)
            if not os.path.exists(a+p): no+=1; continue
            assert os.path.getsize(a+p)==128**3; os.makedirs(os.path.dirname(b+p),exist_ok=True); os.replace(a+p,b+p); mv+=1
    else:
        J=json.load(open(a+"/zarr.json")); assert J==json.load(open(b+"/zarr.json")); C=J["chunk_grid"]["configuration"]["chunk_shape"][0]; c=J["codecs"][0]["configuration"]["chunk_shape"][0]; assert c==128; N=C//c; S={}
        for k in K.tolist(): S.setdefault(tuple(v//N for v in k),[]).append(tuple(v%N for v in k))
        for s,L in S.items():
            p="/c/%d/%d/%d"%s
            if not os.path.exists(a+p): no+=len(L); continue
            if not os.path.exists(b+p): os.makedirs(os.path.dirname(b+p),exist_ok=True); os.replace(a+p,b+p); mv+=len(L); continue
            z=os.path.getsize(a+p); assert z==os.path.getsize(b+p),(n,s); h=os.open(a+p,os.O_RDONLY); g=os.open(b+p,os.O_RDWR); t=16*N**3+4; ix=os.pread(h,t,z-t); assert ix==os.pread(g,t,z-t),(n,s,"index"); I=np.frombuffer(ix[:-4],"<u8").reshape(N,N,N,2)
            for q in L:
                o,m=(int(v) for v in I[q])
                if o==2**64-1: no+=1; continue
                d=os.pread(h,m,o); assert len(d)==m and d.strip(b"\0"); os.pwrite(g,d,o); assert os.pread(g,m,o)==d; cp+=1
            os.close(h); os.close(g); os.remove(a+p)
    new=[k for k in map(tuple,K.tolist()) if k not in old]; open(f"{B}/{n}.done","a").writelines("%d %d %d\n"%k for k in new); os.rename(f,f+".merged"); print(n[:14],"moved",mv,"copied",cp,"empty",no,"lines",len(new),"of",len(K),flush=True)
print("MERGEDONE")
