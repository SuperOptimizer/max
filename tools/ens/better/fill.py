"""fill.py GEO LIST.lst OUTDIR OUT.lst [--jobs 12] [--test N]: the ground nobody spoke about, behind a sheet's written face and in the air before it, becomes blank by place (2) in the label volumes a list names.
The label volumes know a slab of some 3 voxels on the written face (1 blank, 3.. ink) and blank by place on about half of the rest; what the net says of the papyrus' inside is asked for only there, and it paints the weave (docs/ink-train.md, 28 December). GEO: the strip's nodes (packgeo.py),
one a line from strip.xyz, the normal pointing into the sheet. From every point of the strip whose own face is labelled (a word of the readers at -3 to +1 voxels) a ray runs 2 to 7 voxels in and 5 to 8 out; a voxel with no label on it becomes 2, up to 3 voxels before the next labelled face on the ray. No word, no fill:
held-out ground, which has no labels, stays without. Changed chunks are written, the rest are links. The list's windows stay, only the volumes' folder changes"""
import sys,os,json,glob,time,subprocess,numpy as np,numcodecs; from multiprocessing import Pool
C=128; M=14; BL=256; W_=None; EXE=os.environ.get("FILL",os.path.dirname(os.path.abspath(__file__))+"/../../../out/fill")   # (depths and the loop: src/fill.c)
def load(geo):   # nodes: u16 (4 a voxel of the half scale) differences along the strip, zstd; known: bits
    J=json.load(open(geo+"/geo.json")); z=numcodecs.Zstd(); H,L=J["shape"]; K=np.unpackbits(np.frombuffer(z.decode(open(geo+"/known.zst","rb").read()),"u1"))[:H*L].reshape(H,L).astype(bool); X=np.empty((H,L,3),"f4")
    for i in range(3): X[...,i]=np.cumsum(np.frombuffer(z.decode(open(f"{geo}/x{i}.zst","rb").read()),"<i2").reshape(H,L),axis=1,dtype="i4")*(2/J["steps"])-.5
    return X,K
def chunk(v,k):
    f=f"{v}/{SEP.join(map(str,k))}"
    return np.frombuffer(COD.decode(open(f,"rb").read()) if COD else open(f,"rb").read(),"u1").reshape(C,C,C) if os.path.exists(f) else None
def block(a):   # one block of 256^3 of one volume
    v,o,I=a; o=np.array(o)*BL; lo=o-M; S=BL+2*M; V=np.zeros((S,S,S),"u1")
    for k in np.ndindex(4,4,4):
        k=np.array(k)-1+o//C; b=k*C-lo; s=np.maximum(b,0); e=np.minimum(b+C,S)
        if (k<0).any() or (e<=s).any(): continue
        c=chunk(v,k)
        if c is not None: V[tuple(map(slice,s,e))]=c[tuple(map(slice,s-b,e-b))]
    r=np.concatenate([RR[a:b] for a,b in I]); c=np.concatenate([CC[a:b] for a,b in I]); u=X[r,c]; m=((u>lo-9)&(u<lo+S+9)).all(1); r,c=r[m],c[m]
    if not len(r): return (0,)*7
    x=np.stack([X[r,c],X[r,c+1],X[r+1,c],X[r+1,c+1]]); n=np.cross((x[1]-x[0]+x[3]-x[2]),(x[2]-x[0]+x[3]-x[1])); l=np.linalg.norm(n,axis=-1,keepdims=True); n/=np.maximum(l,1e-6); ok=(np.linalg.norm(x[1]-x[0],axis=-1)<20)&(np.linalg.norm(x[2]-x[0],axis=-1)<20)&(l[:,0]>8)
    q=np.concatenate([x[0]-lo,x[1]-lo,x[2]-lo,x[3]-lo,n],1)[ok].astype("<f4"); global W_
    if W_ is None: W_=subprocess.Popen([EXE],stdin=subprocess.PIPE,stdout=subprocess.PIPE)
    W_.stdin.write(np.array([S,len(q)],"<i4").tobytes()+V.tobytes()+q.tobytes()); W_.stdin.flush(); F=np.frombuffer(W_.stdout.read(S**3),"u1").reshape(S,S,S); n1,n0,n2=np.frombuffer(W_.stdout.read(24),"<i8")
    out=[]
    for k in np.ndindex(2,2,2):
        k=np.array(k); s=M+k*C; h=tuple(slice(a,a+C) for a in s); k=k+o//C
        if (F[h]!=V[h]).any():
            f=f"{OUT}/{os.path.basename(v)}/{SEP.join(map(str,k))}"; os.makedirs(os.path.dirname(f),exist_ok=True)
            if os.path.exists(f): os.remove(f)
            open(f,"wb").write(COD.encode(F[h].tobytes()) if COD else F[h].tobytes()); out.append(int((F[h]!=V[h]).sum()))
    return len(out),sum(out),int((V[M:-M,M:-M,M:-M]==2).sum()),int((V[M:-M,M:-M,M:-M]==1).sum()+(V[M:-M,M:-M,M:-M]>2).sum()),int(n0),int(n2),int(n1)
if __name__=="__main__":
    a=sys.argv; GEO,LIST,OUT,NEW=a[1:5]; jobs=int(a[a.index("--jobs")+1]) if "--jobs" in a else 12; test=int(a[a.index("--test")+1]) if "--test" in a else 0; t0=time.time(); X,K=load(GEO); Q=K[:-1,:-1]&K[1:,:-1]&K[:-1,1:]&K[1:,1:]; print("strip",K.shape,"known quads %.1fM"%(Q.sum()/1e6),"%.0f s"%(time.time()-t0),flush=True)
    W=[l.split() for l in open(LIST)]; vol={}
    for w in W:
        assert [float(u) for u in w[8:20]]==[1,0,0,0,0,1,0,0,0,0,1,0],"a label volume that does not lie on its scan"; o=np.array(w[:3],int); d=int(w[3]); s=vol.setdefault(w[7],set()); s.update((z,y,x) for z in range(o[0]//BL,(o[0]+d-1)//BL+1) for y in range(o[1]//BL,(o[1]+d-1)//BL+1) for x in range(o[2]//BL,(o[2]+d-1)//BL+1))
    if test: vol=dict(list(vol.items())[:test])
    r,c=np.nonzero(Q); p=X[r,c]; g=(p/BL).astype("i4"); N=int(g.max())+2; need=np.zeros((N,)*3,bool)
    for s in vol.values():
        for b in s: need[tuple(slice(max(u-1,0),u+2) for u in b)]=True
    m=need[tuple(g.T)]; r,c,g=r[m].astype("i4"),c[m].astype("i4"),g[m]; del p; b=g@np.array([1<<20,1<<10,1]); o=np.argsort(b,kind="stable"); b=b[o]; r,c=r[o],c[o]; ub,st=np.unique(b,return_index=True); st=np.r_[st,len(b)]; at={int(u):(st[i],st[i+1]) for i,u in enumerate(ub)}; print("quads near the list's blocks %.1fM, volumes %d"%(len(r)/1e6,len(vol)),"%.0f s"%(time.time()-t0),flush=True); tot=np.zeros(7); RR,CC=r,c
    for v,s in vol.items():
        z=json.load(open(v+"/.zarray")); assert z["chunks"]==[C]*3; SEP=z.get("dimension_separator","."); COD=numcodecs.get_codec(z["compressor"]) if z.get("compressor") else None; T=[]
        for o in sorted(s):
            I=[at[u] for k in np.ndindex(3,3,3) for u in [((o[0]+k[0]-1)<<20)+((o[1]+k[1]-1)<<10)+o[2]+k[2]-1] if u in at]   # (the block's quads and its neighbours', block() takes those near its rim)
            if I: T.append((v,o,I))
        if jobs<2: R=np.array([block(t) for t in T]).reshape(-1,7)
        else:
            with Pool(jobs) as e: R=np.array(e.map(block,T,chunksize=1)).reshape(-1,7)
        tot+=R.sum(0); n=0
        for f in glob.glob(v+"/.z*")+[f for o in s for k in np.ndindex(2,2,2) for f in [f"{v}/{SEP.join(str(o[i]*2+k[i]) for i in range(3))}"] if os.path.exists(f)]:
            g=f"{OUT}/{os.path.basename(v)}/{os.path.relpath(f,v)}"
            if not os.path.exists(g): os.makedirs(os.path.dirname(g),exist_ok=True); os.link(f,g); n+=1
    open(NEW,"w").write("\n".join(" ".join(w[:7]+[OUT+"/"+os.path.basename(w[7])]+w[8:]) for w in W if w[7] in vol)+"\n")
    print("FILLED chunks %d; voxels made blank by place %.1fM, there were %.1fM, on faces %.1fM; behind labelled faces %.2f of the ground 2 to 7 voxels in had no word, %.2f of that is filled; %.0f s"%(tot[0],tot[1]/1e6,tot[2]/1e6,tot[3]/1e6,tot[4]/max(tot[6]*6,1),tot[5]/max(tot[4],1),time.time()-t0))
