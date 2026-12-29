"""turnjudge.py: held-out turns of an unwrapped scroll (turnhold.py) as a judge: a net's answer on the sheet against the teachers' mean there. Agreement with teachers, not proof of ink
  pts MAP LABDIR OUT.npz C0-C1[:ROW0-ROW1] ..   (before holdout.py blanks them) the turns' nodes of grade 2 and 3, two each way, with their normals and what the teachers' volumes LABDIR/BOX.zarr hold there (1 + 254 p, the largest within a voxel along the normal), and OUT.lst: the chunks of 192 that infer reads for them. SEEN=whole.npz (G lab, a point every 4 nodes): marks what had a label of its own in a crop of an earlier run, 1 mm round it included. PART=.3: that share of the places of 4.8 mm, by lot (a cm2 costs about 45 chunks, 11 s)
  score PTS.npz LO,HI FIRST=MAP NAME=MAP ..   MAP: infer's volume. The answer: the largest along the normal, 4 voxels to each side, of means over 1.5 voxels. Target: the mean stretched from LO to HI (as stretch.sh: .276,.760 on vctomo), ink over .5, blank to .05. By turn and in all, apart for ground that no crop had a label on; errors by places of 4.8 mm, paired with FIRST; and what lies over .5 of ink and blank"""
import sys,os,re,json,numpy as np; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
def sample(d,p):   # u8 zarr v2 at the nearest voxel; what has no chunk is 0
    import numcodecs
    if not os.path.exists(d+"/.zarray"): d+="/0"
    J=json.load(open(d+"/.zarray")); n=np.array(J["chunks"]); s=J.get("dimension_separator","."); z=numcodecs.get_codec(J["compressor"]) if J.get("compressor") else None; q=np.rint(p).astype(np.int64); c=q//n; key=c@np.array([1<<40,1<<20,1]); o=np.argsort(key,kind="stable"); st=np.r_[np.unique(key[o],return_index=True)[1],len(o)]; out=np.zeros(len(p),np.uint8); no=0
    for a,b in zip(st[:-1],st[1:]):
        I=o[a:b]; k=c[I[0]]; f=d+"/"+s.join(map(str,k))
        if not os.path.exists(f): no+=len(I); continue
        v=open(f,"rb").read(); v=np.frombuffer(z.decode(v) if z else v,np.uint8).reshape(n); r=q[I]-k*n; out[I]=v[r[:,0],r[:,1],r[:,2]]
    return out,no
def along(I):   # the points I of the map in G0: the largest mean along the normal, and whether anything was read there; every chunk unpacked once
    import numcodecs; from scipy.ndimage import uniform_filter1d
    d,P,N,O=G0; d=d if os.path.exists(d+"/.zarray") else d+"/0"; J=json.load(open(d+"/.zarray")); n=np.array(J["chunks"]); s=J.get("dimension_separator","."); z=numcodecs.get_codec(J["compressor"]) if J.get("compressor") else None
    q=np.rint(P[I][None]+O[:,None,None]*N[I][None]).astype(np.int64).reshape(-1,3); c=q//n; o=np.argsort(c@np.array([1<<40,1<<20,1]),kind="stable"); k=c[o]; st=np.r_[0,np.flatnonzero((np.diff(k,axis=0)!=0).any(1))+1,len(o)]; out=np.zeros(len(q),np.uint8)
    for a,b in zip(st[:-1],st[1:]):
        f=d+"/"+s.join(map(str,k[a]))
        if os.path.exists(f): v=open(f,"rb").read(); v=np.frombuffer(z.decode(v) if z else v,np.uint8).reshape(n); r=q[o[a:b]]-k[a]*n; out[o[a:b]]=v[r[:,0],r[:,1],r[:,2]]
    A=out.reshape(len(O),len(I)).astype("f4"); return uniform_filter1d(A,3,axis=0)[1:-1].max(0),(A>0).any(0)
if sys.argv[1]=="pts":
    from turnhold import ground; F,LAB,OUT=sys.argv[2:5]; X,g=ground(F); S=[tuple(map(int,re.split("[-:]",s))) for s in sys.argv[5:]]; P=[];N=[];T=[];R=[];K=[]
    for j,(a,b,*rw) in enumerate(S):
        x=X[:,a:b+2].astype(np.float64); G=(g[:,a:b+2]>=2)&np.isfinite(x[...,0]); G[:rw[0] if rw else 0]=False; G[rw[1]+1 if rw else len(G):]=False; du=np.gradient(x,axis=0); dv=np.gradient(x,axis=1); n=np.cross(dv,du); n/=np.maximum(np.linalg.norm(n,axis=-1,keepdims=True),1e-6)
        q=G[:-1,:-1]&G[1:,:-1]&G[:-1,1:]&G[1:,1:]&np.isfinite(n[:-1,:-1]).all(-1); r,c=np.nonzero(q)
        for i,k in ((0,0),(0,1),(1,0),(1,1)):
            u,v=.25+.5*i,.25+.5*k; f=lambda A: (A[r,c]*(1-u)+A[r+1,c]*u)*(1-v)+(A[r,c+1]*(1-u)+A[r+1,c+1]*u)*v; P.append(f(x)); N.append(n[r,c]); R.append(np.stack([r+u,c+a+v],1)); T.append(np.full(len(r),j))
    P,N,T,R=(np.concatenate(v) for v in (P,N,T,R)); t=np.zeros(len(P),np.uint8)
    import glob
    for V in sorted(glob.glob(LAB+"/*-x[0-9]*[0-9].zarr")):
        lo=np.array([int(w[1:]) for w in os.path.basename(V)[:-5].split("-")[-3:]]); m=np.flatnonzero(((P>lo-700)&(P<lo+1536+700)).all(1))   # (a box holds whole pieces: they reach over its sides)
        for d in (-1,0,1):
            if len(m): s=sample(V,P[m]+d*N[m])[0]; t[m]=np.maximum(t[m],np.where(s==2,1,s))
    k=t>0; W=np.unique(np.c_[T,R//64],axis=0,return_inverse=True)[1].ravel(); k&=(np.random.default_rng(211).permutation(W.max()+1)<float(os.environ.get("PART","1"))*(W.max()+1))[W]; P,N,T,R,t=P[k],N[k],T[k],R[k],t[k]; new=np.zeros(len(P),bool)
    if "SEEN" in os.environ: from scipy.ndimage import binary_dilation; z=np.load(os.environ["SEEN"]); A=np.zeros(z["G"].shape,bool); A[z["G"]]=z["lab"]; A=binary_dilation(A,iterations=3); new=~A[np.minimum(R[:,0].round().astype(int)//4,A.shape[0]-1),np.minimum(R[:,1].round().astype(int)//4,A.shape[1]-1)]
    C=np.unique(np.concatenate([np.floor((P+d*N)/192).astype(int) for d in (-5,0,5)]),axis=0); np.savetxt(OUT[:-4]+".lst",C,"%d"); np.savez_compressed(OUT,P=P.astype("f4"),n=N.astype("f4"),t=t,turn=T.astype("u1"),rc=R.astype("f4"),new=new); a=(37.45e-4)**2
    print(len(P),"points, %.1f cm2, by turn"%(len(P)*a),[round(float((T==j).sum()*a),1) for j in range(len(S))],"; never labelled in a crop before: %.1f cm2; over .5 of the raw mean: %.3f; %d chunks to read"%(new.sum()*a,(t>128).mean(),len(C)))
else:
    from scipy.ndimage import uniform_filter1d; Z=np.load(sys.argv[2]); lo,hi=map(float,sys.argv[3].split(",")); NET=[x.split("=") for x in sys.argv[4:]]; P,N=Z["P"].astype(float),Z["n"].astype(float); t=((Z["t"].astype(float)-1)/254-lo)/(hi-lo); T,rc=Z["turn"],Z["rc"]; new=Z["new"] if "new" in Z.files else np.zeros(len(P),bool); Y=[]; ok=np.ones(len(P),bool); O=np.arange(-9,10)*.5; from multiprocessing import Pool; order=np.argsort(np.floor(P/192).astype(np.int64)@np.array([1<<40,1<<20,1]),kind="stable")
    for n,d in NET:
        G0=(d,P,N,O)
        with Pool(int(os.environ.get("JOBS","16"))) as e: R=e.map(along,np.array_split(order,256),chunksize=1)   # (forked: points and map as they stand; each works through a run of neighbouring chunks)
        y=np.zeros(len(P),"f4"); s=np.zeros(len(P),bool); y[order],s[order]=(np.concatenate([r[k] for r in R]) for k in (0,1)); ok&=s; Y.append(y)
    if (~ok).mean()>.02: print("NOT READ: %.3f of the points"%(~ok).mean())
    i,b=t>.5,t<=.05; blk=np.unique(np.c_[T,rc//64],axis=0,return_inverse=True)[1].ravel(); rg=np.random.default_rng(1)
    def line(name,m):
        m=m&ok&(i|b); B=np.unique(blk[m],return_inverse=True)[1]; G=B.max()+1 if len(B) else 0; I=i[m]
        if G<6 or I.sum()<200: print(name,"too little"); return
        H=np.zeros((len(NET),2,G,256),"f4"); H[:]=[[np.bincount(B[I==c]*256+np.rint(Y[k][m][I==c]).astype(int),minlength=G*256).reshape(G,256) for c in (0,1)] for k in range(len(NET))]
        def au(w): h=np.tensordot(w,H,(0,2)); A,Bk=h[:,1],h[:,0]; return (A*(np.cumsum(Bk,1)-Bk/2)).sum(1)/np.maximum(A.sum(1)*Bk.sum(1),1)
        v=au(np.ones(G)); E=np.array([au(np.bincount(rg.integers(0,G,G),minlength=G).astype(float)) for _ in range(400)])
        print("%-26s %6.1f cm2, ink %.3f of it, %d places: "%(name,m.sum()*(37.45e-4)**2,I.mean(),G)+", ".join("%s %.3f+-%.3f"%(NET[k][0],v[k],E[:,k].std())+(" (%+.3f+-%.3f)"%(v[k]-v[0],(E[:,k]-E[:,0]).std()) if k else "")+" over .5: ink %.2f blank %.3f"%((Y[k][m][I]>127.5).mean(),(Y[k][m][~I]>127.5).mean()) for k in range(len(NET))))
    line("all",np.ones(len(P),bool)); line("never labelled before",new); line("labelled in a crop before",~new); [line("turn %d"%j,T==j) for j in np.unique(T)]
