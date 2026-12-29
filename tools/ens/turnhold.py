"""turnhold.py MAP CENTRE UM SCAN OUT.txt.gz M HOW..: whole turns of an unwrapped scroll as held-out boxes for holdout.py: cubes of 16 voxels within M voxels of the sheet, joined into runs. MAP: unroll.map (its parts one after another), CENTRE: centre-line-z-y-x.txt of the same unwrap.
HOW: turns c0-c1 c0-c1 .. (map columns), or: lot N SEED ROWS.tsv (lines "c0 c1 yes|perhaps|no", map columns): N turns drawn among those of which most columns with ground lie in a "yes", at least two turns between any two of them.
M: no more than half the distance between two turns (.33 mm in PHerc0211: 17 voxels), so that the neighbours keep their labels: what is held out is the labels of the sheet itself. The scan there is still seen as the neighbours' surroundings. NOT to blank turns whose neighbours are to keep their labels: with M 16 the next turns lost 85 to 100 % of theirs where they lie 15 voxels off; holdfine.py does that. Here the lot, and the boxes for whoever wants the ground round a turn free. Prints the turns, their cm2 and, with SEEN=whole.npz (al: in a crop before), what of them no crop has touched"""
import sys,os,json,gzip,numpy as np
def ground(F,Q=1):   # nodes z y x in voxels (rows, columns, 3), nan: nothing; grades
    import numcodecs.zstd as Z
    f=open(F,"rb"); J=json.loads(f.readline()); h,w,B=J["h"],J["w"],J["block"]; X=np.full((-(-h//Q),-(-w//Q),3),np.nan,"f4"); un=lambda n: np.frombuffer(Z.decompress(f.read(n)),"u1"); assert B%Q==0
    for i,n in enumerate(J["xyz"]):
        q=un(n).reshape(4,-1).T.copy().view("<i4").reshape(h,-1,3); q=np.cumsum(np.cumsum(q,0,dtype="i4"),1,dtype="i4"); a=np.where((q!=0).any(2,keepdims=True),q/J["scale"],np.nan).astype("f4")[::Q,::Q]; X[:,i*B//Q:i*B//Q+a.shape[1]]=a
    for e,n in J["maps"].items():
        if e=="g": return X*2-.5,un(n).reshape(h,w)[::Q,::Q]
        f.seek(n,1)
def turns(X,C):   # the turn's number of every column, from the core outwards: the angle round the centre line, counted on
    c=np.stack([np.interp(X[...,0],C[:,0],C[:,i]) for i in (1,2)],-1); th=np.arctan2(X[...,1]-c[...,0],X[...,2]-c[...,1])
    import warnings; warnings.simplefilter("ignore"); a=np.arctan2(np.nanmedian(np.sin(th),0),np.nanmedian(np.cos(th),0)); ok=np.isfinite(a); u=np.unwrap(a[ok]); u=np.interp(np.arange(len(a)),np.flatnonzero(ok),np.abs(u-u[0])); return np.floor(u/2/np.pi).astype(int)
def runs(R,ax):
    o=[a for a in range(3) if a!=ax]; R=R[np.lexsort((R[:,ax],*[R[:,3+a] for a in o],*[R[:,a] for a in o]))]; new=np.r_[True,~((R[1:,o]==R[:-1,o]).all(1)&(R[1:,[3+a for a in o]]==R[:-1,[3+a for a in o]]).all(1)&(R[1:,ax]==R[:-1,3+ax]))]; s=np.flatnonzero(new); O=R[s].copy(); O[:,3+ax]=R[np.r_[s[1:],len(R)]-1,3+ax]; return O
if __name__=="__main__":
    F,CL,um,scan,OUT,M,how=*sys.argv[1:7],sys.argv[7:]; um=float(um); M=int(M); X,g=ground(F); C=np.array([[float(t) for t in l.split()] for l in open(CL) if l.strip()[:1].isdigit()]); t=turns(X[::4,::4],C); t=np.repeat(t,4)[:X.shape[1]]; G=(g>=2)&np.isfinite(X[...,0]); cm=(8*um*1e-4)**2; n=G.sum(0)
    if how[0]=="lot":
        N,seed=int(how[1]),int(how[2]); yes=np.zeros(len(n),bool)
        for l in open(how[3]):
            q=l.split()
            if len(q)>2 and q[0].isdigit() and q[2]=="yes": yes[int(q[0]):int(q[1])+1]=True
        K=[k for k in np.unique(t) if n[t==k].sum() and n[(t==k)&yes].sum()>.5*n[t==k].sum()]; print(len(K),"turns with rows:",*K); r=np.random.default_rng(seed); P=[]
        for _ in range(1000):   # (the first draw that lies far enough apart)
            P=sorted(int(k) for k in r.permutation(K)[:N])
            if min(np.diff(P),default=9)>2: break
        else: sys.exit("no such draw")
        S=[(int(np.flatnonzero(t==k)[0]),int(np.flatnonzero(t==k)[-1])) for k in sorted(P)]
    else: S=[tuple(map(int,s.split("-"))) for s in how[1:]]
    al=np.load(os.environ["SEEN"])["al"] if "SEEN" in os.environ else None; Q=[]
    for a,b in S:
        I=G[:,a:b+1]; P=X[:,a:b+1][I]; Q.append(P); m=""
        if al is not None:
            z=np.load(os.environ["SEEN"]); GG=z["G"]; A=np.zeros(GG.shape,bool); A[GG]=al; c=slice(-(-a//4),b//4+1); m=", of it never in a crop %.0f"%((GG[:,c]&~A[:,c]).sum()*cm*16)
        print("turn",t[a],"columns %d-%d, z %d to %d: %.1f cm2%s"%(a,b,P[:,0].min(),P[:,0].max(),len(P)*cm,m))
    P=np.concatenate(Q); D=np.array([(i,j,k) for i in (-M,0,M) for j in (-M,0,M) for k in (-M,0,M) if (i*i+j*j+k*k)<=1.01*M*M]); K=np.unique(np.concatenate([np.floor((P+d)/16).astype(np.int64)@[1<<40,1<<20,1] for d in D])); K=np.stack([K>>40,K>>20&(1<<20)-1,K&(1<<20)-1],1); R=np.concatenate([K,K+1],1); v=len(K)
    for ax in (2,1,0): R=runs(R,ax)
    assert ((R[:,3:]-R[:,:3]).prod(1).sum())==v; R*=16
    with gzip.GzipFile(OUT,"wb",mtime=0) as f: f.write((f"# {scan}, level 0 voxels, z0 y0 x0 z1 y1 x1, half-open: the sheet of the turns at map columns {' '.join('%d-%d'%s for s in S)} and {M} voxels round it. No ink net gets a label there\n"+"".join("%d %d %d %d %d %d %g %s\n"%(*r,um,scan) for r in R)).encode())
    print(len(R),"boxes, %.1f M voxels"%(v*4096/1e6))
