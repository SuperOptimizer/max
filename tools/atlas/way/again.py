"""again.py: a strip that was read for ink and is laid once more: which of the old answers still hold? Old and new ground are laid over each other by their place in the scan, never by row and column, for a new count can shift them. numpy, scipy, pyarrow, zstandard; made to run on a rented machine.
again.py get URL DIR              the public unwrap URL as plain files in DIR (its own map/readmap.py)
again.py answers DIR MAPS NAMES UM the ink maps MAPS/NAME (NAMES: a file with their names) as one value a node and net: DIR/p.npy (3, rows, columns; 0 not read, else 1 + 254 p)
again.py match OLD NEW [STEP]     every STEP-th node of NEW's followed ground on OLD's surface: NEW/m.npz. shift: how far the new surface lies from the old one, in voxels along the normal; far: beyond REACH voxels there is no old ground; turn: another number of the turn; torn: its neighbours within 1.2 mm are not the old ones
again.py table OLD NEW            old against new answers by how far the ground moved
again.py need OLD NEW LIMIT       NEW/nodemap.npz, move.py's table: ground on the old surface to within LIMIT voxels; NEW/need.npz: all other followed ground, to be read again (specks under 1 mm left out)
again.py halves NEW [SHARE SEED]   for a strip that showed no writing: NEW/need.npz holds windows of 42 x 30 mm, SHARE (.1) of the followed ground in all: half of it by lot among windows with new ground (every metre has its turn), half where the old surface moved most
again.py cut DIR NEED KEEP [MIN]  a planned strip (strip.py's DIR): pieces of whose own ground more than MIN (.1) is needed stay in its plan, KEEP gets the plan of the others for move.py, chunks named BOX-kept-NN
again.py pair MAPS MOVED OUTA OUTB two readings of one strip (MOVED: the other one's answers brought onto the same strip by move.py): both with only the pixels that all three nets answered in both, for the letters checks
again.py show OLD NEW PLACES OUT MAPS_OLD NAMES_OLD MAPS_NEW NAMES_NEW   the places of a table (what, top, left, height, width, words; pixels of the old maps) before and after, both on the old strip's pixels: OUT-K.jpg, old left, new right, both in the old one's grey scale, as a reader sees them"""
import sys,os,json,time,io,subprocess,numpy as np
REACH=8; CLS=((0,1),(1,2),(2,4),(4,8)); say=lambda *a:print(time.strftime("%H:%M:%S",time.gmtime()),*a,flush=True)
def fetch(u):
    import urllib.request as U
    for t in range(8):
        try: return U.urlopen(U.Request(u,headers={"User-Agent":"python"}),timeout=120).read()
        except OSError as e: x=e; time.sleep(2+3*t)
    raise x
def get(u,d):
    import hashlib; os.makedirs(d,exist_ok=True); L=[l.split("\t") for l in fetch(u+"/files.tsv").decode().splitlines()]; F=sorted(l[0] for l in L if l[0].startswith("map/unroll.map.")); H={l[0]:l[2] for l in L if len(l)>2}
    with open(d+"/unroll.map","wb") as g:
        for f in F: b=fetch(u+"/"+f); assert hashlib.sha256(b).hexdigest()==H[f],"not whole: "+f; g.write(b)
    b=fetch(u+"/map/readmap.py"); assert hashlib.sha256(b).hexdigest()==H["map/readmap.py"]; open(d+"/readmap.py","wb").write(b); subprocess.run([sys.executable,"-I",d+"/readmap.py",d+"/unroll.map",d+"/u"],check=True,stdout=subprocess.DEVNULL); os.remove(d+"/unroll.map")
    for e in "two grit ct sup kind x sure hold air held imp rim".split(): f=f"{d}/u.{e}.npy"; os.path.exists(f) and os.remove(f)
    open(d+"/centre.txt","wb").write(fetch(u+"/centre-line-z-y-x.txt")); open(d+"/um","w").write(str(json.loads(fetch(u+"/strip.json"))["um"])); say(d,np.load(d+"/u.xyz.npy",mmap_mode="r").shape)
def one(a):
    import pyarrow.parquet as pq; u,um=a; t=pq.read_table(io.BytesIO(fetch(u)),columns=["top","left","width","height","v3_core","v4_core","st_core"]); o=[]; k=9.362/(8*um)
    for i in range(t.num_rows):
        y,x,w,h=(int(t.column(c)[i].as_py()) for c in ("top","left","width","height")); r=np.floor((np.arange(y,y+h)+.5)*k+.5).astype(int); c=np.floor((np.arange(x,x+w)+.5)*k+.5).astype(int); r0,c0=r[0],c[0]; H,W=r[-1]-r0+1,c[-1]-c0+1; q=((r-r0)[:,None]*W+(c-c0)).ravel(); V=np.stack([np.frombuffer(t.column(n+"_core")[i].as_buffer(),"u1") for n in ("v3","v4","st")]); ok=(V>0).all(0); n=np.bincount(q[ok],minlength=H*W)
        if ok.any(): o.append((r0,c0,np.stack([np.bincount(q[ok],v[ok],H*W) for v in V]).reshape(3,H,W),n.reshape(H,W)))
    return o
def answers(d,maps,names,um):
    from concurrent.futures import ProcessPoolExecutor
    h,w=np.load(d+"/u.g.npy",mmap_mode="r").shape; S=np.zeros((3,h+2,w+2),"f4"); N=np.zeros((h+2,w+2),"f4"); L=open(names).read().split()
    with ProcessPoolExecutor(10) as e:
        for o in e.map(one,[(maps+"/"+n,float(um)) for n in L],chunksize=2):
            for r,c,s,n in o: a,b=min(s.shape[1],h+2-r),min(s.shape[2],w+2-c); S[:,r:r+a,c:c+b]+=s[:,:a,:b]; N[r:r+a,c:c+b]+=n[:a,:b]
    np.save(d+"/p.npy",np.where(N>=16,np.rint(S/np.maximum(N,1)),0).astype("u1")[:,:h,:w]); open(d+"/um","w").write(str(um)); say(d,len(L),"maps, nodes read:",int((N>=16).sum()))
vox=lambda X:X*2-.5   # cells of the map -> voxels of the scan
def turns(d,s):   # the number of the turn, by the angle about the centre line, every s-th node; bridged ground carries it over
    C=np.loadtxt(d+"/centre.txt",comments="#",ndmin=2); C=C[np.argsort(C[:,0])]; X=np.load(d+"/u.xyz.npy",mmap_mode="r"); G=np.asarray(np.load(d+"/u.g.npy",mmap_mode="r")[::s,::s]); o=np.full(G.shape,np.nan,"f4")
    for i in range(G.shape[0]):
        v=vox(np.asarray(X[i*s,::s],"f8")); j=np.flatnonzero(np.isfinite(v).all(1)&(G[i]>0))
        if len(j)<9: continue
        a=np.arctan2(v[j,1]-np.interp(v[j,0],C[:,0],C[:,1]),v[j,2]-np.interp(v[j,0],C[:,0],C[:,2])); o[i,j]=np.unwrap(a)/(2*np.pi)
    b=None
    for i in range(len(o)):   # every row began its count for itself: whole turns are taken off so that it agrees with the rows above it
        if not np.isfinite(o[i]).any(): continue
        if b is not None: k=np.isfinite(o[i])&np.isfinite(b); o[i]-=np.rint(np.median((o[i]-b)[k])) if k.any() else 0
        b=o[i].copy() if b is None else np.where(np.isfinite(o[i]),o[i],b)
    return o
def solve(X,p,y):   # the points y (voxels) on the surface X, from the rows and columns p on: Newton's step in the surface's own two directions. Rows and columns, the way along the normal (+: towards the core), the whole distance
    h,w=X.shape[:2]; at=lambda r,c:vox(X[np.clip(r,0,h-1).astype(int),np.clip(c,0,w-1).astype(int)].astype("f8"))
    def bil(p): r,c=np.floor(p).T; f,g=(p-np.floor(p)).T[:,:,None]; return (1-f)*(1-g)*at(r,c)+(1-f)*g*at(r,c+1)+f*(1-g)*at(r+1,c)+f*g*at(r+1,c+1)
    p=np.clip(p,0,[h-1.001,w-1.001])
    for _ in range(4):
        b=bil(p); u=(bil(p+[1,0])-bil(p-[1,0]))/2; v=(bil(p+[0,1])-bil(p-[0,1]))/2; e=y-b; a,bb,c=(u*u).sum(1),(u*v).sum(1),(v*v).sum(1); m,n=(e*u).sum(1),(e*v).sum(1); q=np.maximum(a*c-bb*bb,1e-6); st=np.nan_to_num(np.stack([(c*m-bb*n)/q,(a*n-bb*m)/q],1)); p=np.clip(p+np.clip(st,-2,2),0,[h-1.001,w-1.001])
    b=bil(p); e=y-b; u=(bil(p+[1,0])-bil(p-[1,0]))/2; v=(bil(p+[0,1])-bil(p-[0,1]))/2; n=-np.cross(u,v); n/=np.linalg.norm(n,axis=1,keepdims=True)+1e-9; return p,(e*n).sum(1),np.linalg.norm(e,axis=1)   # (the product is taken in z y x, hence the sign)
fits=lambda S,D:(np.abs(S)<=REACH)&(D<=np.abs(S)+4)
def box(a):   # new nodes of one cube of the scan on the old surface
    from scipy.spatial import cKDTree; O,nw,ol=a; X=np.load(O+"/u.xyz.npy",mmap_mode="r"); Y=nw[:,2:]; d,j=cKDTree(ol[:,2:]).query(Y,distance_upper_bound=REACH+18); ok=np.isfinite(d); R=np.full((len(Y),2),np.nan); S=np.full(len(Y),np.nan); D=np.full(len(Y),np.nan)
    if ok.any(): R[ok],S[ok],D[ok]=solve(X,ol[j[ok],:2].astype("f8"),Y[ok].astype("f8"))
    return nw[:,:2],R,S,D
def retry(a): O,p,y=a; return solve(np.load(O+"/u.xyz.npy",mmap_mode="r"),p,y)
def match(O,N,s=4):
    from concurrent.futures import ProcessPoolExecutor
    s=int(s); P=[]; B=768
    for d,k in ((N,s),(O,2)):
        X=np.load(d+"/u.xyz.npy",mmap_mode="r"); G=np.load(d+"/u.g.npy",mmap_mode="r"); L=[]
        for c in range(0,X.shape[1],4096):
            v=vox(np.asarray(X[::k,c:c+4096:k],"f4")); r,q=np.nonzero((np.asarray(G[::k,c:c+4096:k])>=2)&np.isfinite(v).all(2)); L.append(np.c_[r*k,q*k+c,v[r,q]].astype("f4"))
        P.append(np.concatenate(L))
    new,old=P; kn=(new[:,2:]//B).astype(int); o=np.lexsort(kn.T[::-1]); new,kn=new[o],kn[o]; e=np.r_[0,np.flatnonzero((np.diff(kn,axis=0)!=0).any(1))+1,len(kn)]; old=old[np.argsort(old[:,2])]; J=[]
    z0=None; m=REACH+20
    for a,b in zip(e[:-1],e[1:]):   # the cubes come layer by layer, and in a layer by y: the old points are cut down once a layer and once a row
        z,y,x=kn[a]*B
        if z0!=(z,): z0=(z,); y0=None; Lz=old[np.searchsorted(old[:,2],z-m):np.searchsorted(old[:,2],z+B+m)]; Lz=Lz[np.argsort(Lz[:,3])]
        if y0!=y: y0=y; Ly=Lz[np.searchsorted(Lz[:,3],y-m):np.searchsorted(Lz[:,3],y+B+m)]; Ly=Ly[np.argsort(Ly[:,4])]
        q=Ly[np.searchsorted(Ly[:,4],x-m):np.searchsorted(Ly[:,4],x+B+m)]; J.append((O,new[a:b],q if len(q) else np.full((1,5),-1e6,"f4")))
    say(len(new),"new nodes in",len(J),"cubes"); h,w=(-(-v//s) for v in np.load(N+"/u.g.npy",mmap_mode="r").shape); R=np.full((h,w,2),np.nan,"f4"); S=np.full((h,w),np.nan,"f4"); D=S.copy(); K=np.zeros((h,w),bool)
    with ProcessPoolExecutor(10) as x:
        for a,p,q,d in x.map(box,J): i,j=(a//s).astype(int).T; R[i,j]=p; S[i,j]=q; D[i,j]=d; K[i,j]=True
        from scipy.ndimage import median_filter; I0=np.stack(np.meshgrid(np.arange(h)*s,np.arange(w)*s,indexing="ij"),-1); Xn=np.load(N+"/u.xyz.npy",mmap_mode="r")
        for _ in range(3):   # where two turns of the old strip claim one place, the nearest point may lie on the wrong one: who does not go where most of the ground within 2 mm goes tries again from there
            g=fits(S,D); W=np.where(g[...,None],R-I0,1e9).astype("f4"); M=np.stack([median_filter(W[...,z],15) for z in (0,1)],-1); i,j=np.nonzero(K&(M<1e8).all(-1)&(~g|(np.abs(W-M).max(-1)>8))); y=vox(Xn[i*s,j*s].astype("f8")); p=I0[i,j]+M[i,j]; c=np.array_split(np.arange(len(i)),max(1,len(i)//20000)); Z=list(x.map(retry,[(O,p[q],y[q]) for q in c])); p,q,d=(np.concatenate([z[n] for z in Z]) for n in range(3)); k=fits(q,d)&(np.abs(p-I0[i,j]-M[i,j]).max(1)<=8); R[i[k],j[k]]=p[k]; S[i[k],j[k]]=q[k]; D[i[k],j[k]]=d[k]; say(len(i),"tried again,",int(k.sum()),"found")
            if k.sum()<1000: break
    on=K&fits(S,D); T=turns(N,s); U=turns(O,s); i,j=np.nonzero(on); r=np.clip((R[i,j]/s).round().astype(int),0,np.array(U.shape)-1); q=np.zeros((h,w),"i2"); dt=T[i,j]-U[r[:,0],r[:,1]]; dt=dt-np.nanmedian(dt); q[i,j]=np.nan_to_num(np.rint(dt),nan=0)   # (another turn: against the bulk of the strip; one whole number more everywhere is no change)
    n=max(1,round(1200/9.362/8/s)); torn=np.zeros((h,w),bool); W=R-np.stack(np.meshgrid(np.arange(h)*s,np.arange(w)*s,indexing="ij"),-1)   # torn: a neighbour up to 1.2 mm off lies more than .6 mm from where it lay before
    for y in range(-n,n+1,max(1,n//2)):
        for x in range(-n,n+1,max(1,n//2)):
            if (y,x)!=(0,0): Z=np.roll(W,(y,x),(0,1)); k=np.roll(on,(y,x),(0,1)); torn|=on&k&(np.abs(Z-W).max(-1)>600/9.362/8)
    np.savez_compressed(N+"/m.npz",at=R,shift=S,off=D,followed=K,on=on,turn=q,torn=torn,step=s); say("on old ground: %.3f of the new; another turn %.3f, torn %.3f of that"%(on.sum()/K.sum(),(q[on]!=0).mean(),torn[on].mean()))
def table(O,N):
    q=np.load(N+"/m.npz"); s=int(q["step"]); on,S,R,turn,torn=(q[k] for k in ("on","shift","at","turn","torn")); a=np.load(O+"/p.npy",mmap_mode="r"); b=np.load(N+"/p.npy",mmap_mode="r"); i,j=np.nonzero(on); B=np.stack([b[k][::s,::s][i,j] for k in range(3)]).astype("f4"); r,c=R[i,j].T.astype("f8"); r0,c0=np.floor(r).astype(int),np.floor(c).astype(int); f,g=r-r0,c-c0; A=0; ok=(B>0).all(0)
    for y,x,w in ((0,0,(1-f)*(1-g)),(0,1,(1-f)*g),(1,0,f*(1-g)),(1,1,f*g)): v=np.stack([a[k][np.minimum(r0+y,a.shape[1]-1),np.minimum(c0+x,a.shape[2]-1)] for k in range(3)]).astype("f4"); ok&=(v>0).all(0); A=A+w*v
    A=(A-1)/254; B=(B-1)/254; m,n=A.mean(0),B.mean(0); d=np.abs(S[i,j]); t=turn[i,j]!=0; o=torn[i,j]; cm=(s*8*float(open(N+"/um").read())*1e-4)**2; print("ground\tcm2\tr of the mean\tV3\tV4\tStudio\tmarked old\tmarked new\tmarked in both, of either\tmean change")
    def row(n_,k):
        k=k&ok
        if k.sum()<500: print(n_,"%.1f"%(k.sum()*cm),sep="\t"); return
        x,y=m[k],n[k]; e=((x>.5)&(y>.5)).sum()/max(((x>.5)|(y>.5)).sum(),1); print(n_,"%.0f"%(k.sum()*cm),*("%.3f"%np.corrcoef(u[k],v[k])[0,1] for u,v in ((m,n),*zip(A,B))),"%.3f"%(x>.5).mean(),"%.3f"%(y>.5).mean(),"%.2f"%e,"%.3f"%np.abs(x-y).mean(),sep="\t")
    for u,v in CLS: row(f"moved {u} to {v} voxels",(d>=u)&(d<v)&~t&~o)
    row("another turn, neighbours the same",t&~o); row("neighbours not the old ones",o); row("all on old ground",np.ones(len(d),bool)); k=(d>=1)&~t&~o; row("moved 1 and more, towards the core",k&(S[i,j]>0)); row("moved 1 and more, away from it",k&(S[i,j]<0)); print("new ground, cm2\t%.0f"%((q["followed"]&~on).sum()*cm))
def need(O,N,limit):
    from scipy import ndimage as ndi; q=np.load(N+"/m.npz"); s=int(q["step"]); ok=q["on"]&(np.abs(q["shift"])<=float(limit)); at=q["at"]; um=float(open(O+"/um").read()); np.savez_compressed(N+"/nodemap.npz",step=s,old=np.load(O+"/u.g.npy",mmap_mode="r").shape,um=um,row=np.where(ok,at[...,0],np.nan).astype("f4"),col=np.where(ok,at[...,1],np.nan).astype("f4"),off=(np.abs(q["shift"])/2).astype("f4"))
    F=q["followed"]; n=F&~(ok&~q["torn"]); n=ndi.binary_opening(n,np.ones((3,3))); cm=(s*8*um*1e-4)**2; np.savez_compressed(N+"/need.npz",need=np.packbits(n,axis=1),shape=n.shape,step=s,limit=float(limit)); say("followed %.0f cm2, to be read again %.0f"%(F.sum()*cm,n.sum()*cm))
def halves(N,share=.1,seed=2026):
    q=np.load(N+"/m.npz"); s=int(q["step"]); F=q["followed"]; on=q["on"]; S=np.where(on,np.abs(np.nan_to_num(q["shift"])),0); um=float(open(N+"/um").read()); cm=(s*8*um*1e-4)**2; new=F&~on; h,w=F.shape; p=80//s; o=6//s; H,W=5*p,7*p; I=[np.pad(v.astype("f8"),((1,0),(1,0))).cumsum(0).cumsum(1) for v in (F,new,on,S)]; G=np.random.default_rng(int(seed)); C=[]
    for y in range(o,h-H//2,p):
        for x in range(o,w-W//2,p):
            a,b=min(y+H,h),min(x+W,w); f,n,k,m=(v[a,b]-v[y,b]-v[a,x]+v[y,x] for v in I); C.append((y,x,f,n,k,m))
    C=np.array(C); full=H*W; T=float(share)/2*F.sum(); D=np.zeros((h,w),bool); out={}
    def take(L,name,col):
        g=0; t=[]
        for c in L:
            y,x=map(int,c[:2]); v=np.s_[y:y+H,x:x+W]
            if D[v].any(): continue
            D[v]=True; g+=c[2]; t.append(c)
            if g>=T: break
        t=np.array(t).reshape(-1,6); say(f"{name}: {len(t)} windows, {g*cm:.0f} cm2 of ground, {t[:,3].sum()*cm:.0f} of it new; moved on its old ground, mean {t[:,5].sum()/max(t[:,4].sum(),1):.2f} voxels; metres "+" ".join(str(v) for v in sorted({int(x*s*8*um*1e-6) for x in t[:,1]}))); out[name]=t
    A=C[(C[:,2]>.5*full)&(C[:,3]>.35*C[:,2])]; A=A[G.permutation(len(A))]; m=(A[:,1]*s*8*um*1e-6).astype(int); turn=np.zeros(len(A),int)
    for k in set(m.tolist()): turn[m==k]=np.arange((m==k).sum())//4   # (windows overlap their neighbours in the list: about one in four finds its place free)
    take(A[np.argsort(turn,kind="stable")],"new ground, by lot",3); B=C[(C[:,2]>.6*full)&(C[:,4]>.8*C[:,2])]; take(B[np.argsort(-B[:,5]/B[:,4])],"moved most",5)
    say("the whole strip: %.0f cm2 followed, %.0f new; old ground moved, mean %.2f voxels"%(F.sum()*cm,new.sum()*cm,S[on].mean())); np.savez_compressed(N+"/need.npz",need=np.packbits(D&F,axis=1),shape=F.shape,step=s,limit=np.nan,**{"windows_"+str(i):v for i,v in enumerate(out.values())})
def cut(D,need,K,least=.1):
    q=np.load(need); s=int(q["step"]); n=np.unpackbits(q["need"],axis=1)[:,:q["shape"][1]]>0; P=json.load(open(D+"/plan.json")); J=json.load(open(D+"/strip.json")); assert (-(-J["h"]//s),-(-J["w"]//s))==n.shape,"another strip"; I=np.pad(n,((1,0),(1,0))).cumsum(0,dtype="i8").cumsum(1); cm=(s*8*J["um"]*1e-4)**2; A=[]; B={}; a=b=0.
    for c in P:
        g=[]
        for t in c["t"]:
            r0,c0=divmod(t["row"],1000000); y,x=(r0+6)//s,(c0+6)//s; y1,x1=min(y+80//s,n.shape[0]),min(x+80//s,n.shape[1]); m=(I[y1,x1]-I[y,x1]-I[y1,x]+I[y,x])*cm; own=t["a"]*(80/92)**2
            if m>float(least)*own: g.append(t); a+=own
            else: B.setdefault(c["box"],[]).append(t); b+=own
        if g: A.append({**c,"t":g})
    os.makedirs(K,exist_ok=True); json.dump([dict(name=f"{x}-kept-{i//64:02d}",box=x,t=L[i:i+64]) for x,L in B.items() for i in range(0,len(L),64)],open(K+"/plan.json","w")); json.dump(J,open(K+"/strip.json","w")); json.dump(A,open(D+"/plan.json","w")); say("to be read: %d pieces, %.0f cm2; kept: %d pieces, %.0f cm2"%(sum(len(c["t"]) for c in A),a,sum(map(len,B.values())),b))
def pair1(a):
    import pyarrow as pa,pyarrow.parquet as pq; A,B,X,Y,f=a; K=("v3_core","v4_core","st_core"); t={q["id"]:q for q in pq.read_table(f"{B}/{f}",columns=["id",*K]).to_pylist()}; o=[[],[]]; n=m=0
    for q in pq.read_table(f"{A}/{f}",columns=["id","grade","z","top","left","height","width",*K]).to_pylist():
        u=[np.frombuffer(q[k],"u1") for k in K]; m+=(np.stack(u)>0).all(0).sum()
        if q["id"] not in t: continue
        v=[np.frombuffer(t[q["id"]][k],"u1") for k in K]; g=(np.stack(u+v)>0).all(0); n+=int(g.sum())
        if g.any(): [o[i].append({**q,**{k:np.where(g,w,0).astype("u1").tobytes() for k,w in zip(K,W)},"mask":(g*2).astype("u1").tobytes()}) for i,W in enumerate((u,v))]
    for i,O in enumerate((X,Y)): o[i] and pq.write_table(pa.Table.from_pylist(o[i]),f"{O}/{f}",compression="zstd",use_dictionary=False,row_group_size=32)
    return n,int(m)
def pair(A,B,X,Y):
    from concurrent.futures import ProcessPoolExecutor; [os.makedirs(d,exist_ok=True) for d in (X,Y)]; F=sorted(set(os.listdir(A))&set(os.listdir(B)))
    with ProcessPoolExecutor(8) as e: q=np.array(list(e.map(pair1,[(A,B,X,Y,f) for f in F]))).sum(0)*(9.362e-4)**2
    say(len(F),"files; read in the first %.0f cm2, in both %.0f"%(q[1],q[0]))
def near(names,V):   # the map files whose box holds one of the points V (z y x), give or take a piece
    import re; q=np.unique((V//128).astype(int),axis=0)*128+64; o=[]
    for n in names:
        b=np.array([int(v) for v in re.search(r"z(\d+)-y(\d+)-x(\d+)",n).groups()])
        if ((q>=b-600)&(q<b+1536+600)).all(1).any(): o.append(n)
    return o
def piece(a):   # nets: which of the three go into the mean; (3,): Reader V5's own maps, which hold it alone
    import pyarrow.parquet as pq; u,k,nets=a; five=tuple(nets)==(3,); nets=(0,) if five else nets; K=["v5"] if five else ["v3","v4","st"]; t=pq.read_table(io.BytesIO(fetch(u)),columns=["top","left","width","height"]+[n+"_core" for n in K]); o=[]
    for i in range(t.num_rows):
        y,x,w,h=(int(t.column(c)[i].as_py()) for c in ("top","left","width","height")); V=np.stack([np.frombuffer(t.column(n+"_core")[i].as_buffer(),"u1").reshape(h,w) for n in K]).astype("f4"); ok=(V>0).all(0); m=np.where(ok,(V[list(nets)].mean(0)-1)/254,0); r=np.arange(y,y+h)//k; c=np.arange(x,x+w)//k; H,W=r[-1]-r[0]+1,c[-1]-c[0]+1; q=((r-r[0])[:,None]*W+c-c[0]).ravel(); n=np.bincount(q,ok.ravel(),H*W); o.append((r[0],c[0],(np.bincount(q,m.ravel(),H*W)).reshape(H,W),n.reshape(H,W)))
    return o
def canvas(maps,names,k,y0,x0,h,w,nets=(0,1,2)):   # the nets' mean, k x k pixels to one, from (y0, x0) on (in such steps); nan: not read
    from concurrent.futures import ProcessPoolExecutor
    S=np.zeros((h,w),"f4"); N=np.zeros((h,w),"f4")
    with ProcessPoolExecutor(8) as e:
        for o in e.map(piece,[(maps+"/"+n,k,nets) for n in names]):
            for r,c,s,n in o:
                a,b=max(r-y0,0),max(c-x0,0); A,B=min(r-y0+s.shape[0],h),min(c-x0+s.shape[1],w)
                if A>a and B>b: S[a:A,b:B]+=s[a-r+y0:A-r+y0,b-c+x0:B-c+x0]; N[a:A,b:B]+=n[a-r+y0:A-r+y0,b-c+x0:B-c+x0]
    return np.where(N>=k*k/4,S/np.maximum(N,1),np.nan)
def onto(N,s,V,i,j,h,w):   # the points V (pixels i, j of a picture h x w) on N's surface; s: its followed nodes near them (row, column, z y x). Rows and columns, way along the normal, distance
    from concurrent.futures import ProcessPoolExecutor; from scipy.ndimage import median_filter; ch=np.array_split(np.arange(len(V)),max(1,len(V)//200000))
    with ProcessPoolExecutor(8) as e: Z=list(e.map(box,[(N,np.c_[i[c],j[c],V[c]],s) for c in ch]))
    R=np.concatenate([z[1] for z in Z]); S=np.concatenate([z[2] for z in Z]); D=np.concatenate([z[3] for z in Z]); Q=np.full((h,w,2),1e9,"f4"); g_=np.isfinite(R).all(1)&(np.abs(S)<=REACH)&(D<=np.abs(S)+4); Q[i[g_],j[g_]]=R[g_]; M=np.stack([median_filter(Q[...,z],5) for z in (0,1)],-1)[i,j]; b=(M<1e8).all(1)&(~g_|(np.abs(R-M).max(1)>3)); R[b]=M[b]; S[b&~g_]=0; D[b]=np.minimum(np.nan_to_num(D[b],nan=0),np.abs(S[b])); return R,S,D   # (single points that fell on another sheet, or on none, go where the points round them go)
def followed(N):   # a strip's followed nodes, every second: row, column, z y x in voxels
    X=np.load(N+"/u.xyz.npy",mmap_mode="r"); G=np.load(N+"/u.g.npy",mmap_mode="r"); o=[]
    for c in range(0,X.shape[1],4096): v=vox(np.asarray(X[::2,c:c+4096:2],"f4")); i,j=np.nonzero((np.asarray(G[::2,c:c+4096:2])>=2)&np.isfinite(v).all(2)); o.append(np.c_[i*2,j*2+c,v[i,j]].astype("f4"))
    return np.concatenate(o)
def show(O,N,places,out,mo,no,mn,nn):
    from PIL import Image,ImageDraw,ImageFont; from scipy.ndimage import map_coordinates; F=ImageFont.load_default(26); um=[float(open(d+"/um").read()) for d in (O,N)]; K=[9.362/(8*u) for u in um]; Xo=np.load(O+"/u.xyz.npy",mmap_mode="r"); Go=np.load(O+"/u.g.npy",mmap_mode="r"); no,nn=(open(f).read().split() for f in (no,nn)); assert um[0]==um[1],"another scan"
    n2=followed(N); L=[l.split("\t") for l in open(places).read().splitlines()[1:]]
    for q,(what,top,left,H,W,words) in enumerate(L):
        top,left,H,W=map(int,(top,left,H,W)); k=4 if W>5000 else 2; h,w=H//k,W//k; y0,x0=top//k,left//k; rr=(np.arange(y0,y0+h)+.5)*k*K[0]; cc=(np.arange(x0,x0+w)+.5)*k*K[0]; g=np.stack(np.meshgrid(rr,cc,indexing="ij")); a,b=int(rr[0])-2,int(cc[0])-2; a=max(a,0); sub=vox(np.asarray(Xo[a:int(rr[-1])+4,b:int(cc[-1])+4],"f8")); gr=np.asarray(Go[a:int(rr[-1])+4,b:int(cc[-1])+4]); at=[g[0]-a,g[1]-b]; Y=np.stack([map_coordinates(sub[...,z],at,order=1,mode="nearest") for z in range(3)],-1); on=np.isfinite(Y).all(2)&(map_coordinates((gr>=2).astype("f4"),at,order=0)>0); i,j=np.nonzero(on); V=Y[i,j]; lo,hi=V.min(0)-40,V.max(0)+40; old=canvas(mo,near(no,V),k,y0,x0,h,w); s=n2[((n2[:,2:]>=lo)&(n2[:,2:]<hi)).all(1)]; new=np.full((h,w),np.nan,"f4"); mv=np.full(len(V),np.nan)
        if len(s):
            R,S,D=onto(N,s,V,i,j,h,w)
            ok=np.isfinite(R).all(1)&(np.abs(S)<=REACH)&(D<=np.abs(S)+4); mv=np.where(ok,-S,np.nan); p=R/K[1]/k-.5; a,b=np.floor(p[ok].min(0)).astype(int)-1; A,B=np.ceil(p[ok].max(0)).astype(int)+3; a,b=max(a,0),max(b,0); C=canvas(mn,near(nn,V),k,a,b,A-a,B-b); u=map_coordinates(np.nan_to_num(C),[p[ok,0]-a,p[ok,1]-b],order=1); m=map_coordinates(np.isfinite(C).astype("f4"),[p[ok,0]-a,p[ok,1]-b],order=1); new[i[ok],j[ok]]=np.where(m>.5,u/np.maximum(m,.5),np.nan)
        f=old[np.isfinite(old)]; wh,bl=np.median(f),np.percentile(f,99); I=Image.new("L",(2*w+20,h+44),255); D_=ImageDraw.Draw(I); both=np.isfinite(old)&np.isfinite(new)
        for t,A in enumerate((old,new)): I.paste(Image.fromarray(np.where(np.isfinite(A),245-225*np.clip((np.nan_to_num(A)-wh)/(bl-wh),0,1),190).astype("u1")[:,::-1]),(t*(w+20),44)); D_.text((t*(w+20)+6,6),f"{'before' if t==0 else 'after'}   {left*9.362e-4:.1f} to {(left+W)*9.362e-4:.1f} cm from the core, {top*9.362e-4:.1f} to {(top+H)*9.362e-4:.1f} cm down",fill=0,font=F)
        I.save(f"{out}-{q}.jpg",quality=90); say(what,words,f"| read before {np.isfinite(old).mean():.2f}, after {np.isfinite(new).mean():.2f} of the picture; r where both are {np.corrcoef(old[both],new[both])[0,1] if both.sum()>99 else np.nan:.3f}; moved, median and 90 in 100, voxels {np.nanmedian(np.abs(mv)):.2f} {np.nanpercentile(np.abs(mv),90):.2f}")
if __name__=="__main__": {"show":show,"need":need,"halves":halves,"pair":pair,"cut":cut,"get":get,"answers":answers,"match":match,"table":table}[sys.argv[1]](*sys.argv[2:])
