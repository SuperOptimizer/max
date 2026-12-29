"""wayup.py cut ID LIST OUT | run OUT WEIGHTS | say OUT: does Reader V3 answer more strongly when letters stand upright? On a machine with a card, beside max-wt/atlas/tools.
cut: the scan along the strip round each scrap of LIST (NAME CM_FAR CM_NEAR TOP BOTTOM a line), as a reader sees it (the outer end left, seen from the core), 17 layers of 9.362 um, the core side last: OUT/NAME.npy [17][768][W], W a multiple of 192.
run: V3 (ink_9um@reader-v3; windows of 384 every 192, each alone, laid over one another with a cosine) on every scrap as it is, turned by 180 degrees, mirrored left-right and up-down; the answers turned back: OUT/ans.npz.
say: the strokes are where the mean of the four answers says ink inside the scrap's box; an answer's strength: its mean log odds on the strokes less that on the rest of the box."""
import sys,os,io,json,subprocess,tempfile,time,numpy as np; from scipy import ndimage as ndi; sys.path[:0]=["max-wt/atlas/tools/atlas","max-wt/atlas/tools"]
UM=9.362; H=768; L=8; NAMES=("as laid","turned 180","mirrored l-r","mirrored u-d"); T=(lambda q:q,lambda q:q[...,::-1,::-1],lambda q:q[...,::-1],lambda q:q[...,::-1,:])
def nodes(I,J,c0,c1,r0,r1):   # nodes [r0:r1, c0:c1] (column 0 at the core) as voxels z y x
    if I=="0841": return np.array(np.load("m/u.xyz.npy",mmap_mode="r")[r0:r1,c0:c1],"f8")*2-.5
    import tarfile,zstandard,tifffile,urllib.request as U; B=J["strips"]; w=J["w"]; o=np.full((r1-r0,c1-c0,3),np.nan); per=int(round(49.99/(8*J["um"]*1e-4)))
    for k in range(20):   # strips count from the outer end, columns of the picture run from the outer end
        f=f"new/{I}/strip-{k:03d}.npy"; a,b=w-c1,w-c0; s0=STARTS[k]
        if b<=s0 or a>=s0+STARTS_W: continue
        if not os.path.exists(f):
            t=tarfile.open(fileobj=io.BytesIO(zstandard.ZstdDecompressor().stream_reader(io.BytesIO(U.urlopen(U.Request(f"{B}/strip-{k:03d}.tar.zst",headers={"User-Agent":"python"}),timeout=90).read())).read())); d={os.path.basename(m.name):m for m in t.getmembers()}; np.save(f,np.stack([tifffile.imread(io.BytesIO(t.extractfile(d[q+".tif"]).read())) for q in "zyx"],-1).astype("f4"))
        X=np.load(f,mmap_mode="r"); i0,i1=max(a,s0),min(b,s0+X.shape[1])
        if i1<=i0: continue
        q=np.array(X[r0:r1,i0-s0:i1-s0],"f8"); q[q[...,0]<0]=np.nan; o[:,(w-i1)-c0:(w-i0)-c0]=q[:,::-1]
    return o
STARTS=[]; STARTS_W=7400
def part(a):
    from zr import read; d,v,N,S_,sh,st=G; i,j=a; q,n=v[i:i+96,j:j+96],N[i:i+96,j:j+96]; b=np.zeros((2*L+1,*q.shape[:2]),"u1")
    if not np.isfinite(q).all(): return b
    E=np.concatenate([(q-n*(L+1)*st).reshape(-1,3),(q+n*(L+1)*st).reshape(-1,3)]); lo=np.floor(E.min(0)-1).astype(int).clip(0); hi=np.minimum(np.ceil(E.max(0)).astype(int)+2,sh)
    if (hi-lo<=1).any() or np.prod((hi-lo).astype(float))>4e8: return b
    V=read(d,*map(int,lo),*map(int,hi-lo)).astype("f4")
    for k in range(-L,L+1): b[k+L]=np.rint(ndi.map_coordinates(V,[*np.moveaxis(q+n*k*st-lo,-1,0)],order=1,mode="nearest"))
    return b
def cut(I,lst,O):
    import ct,multiprocessing as mp; global G; J=json.load(open(f"new/{I}/d/strip.json")); os.makedirs(O,exist_ok=True); n8=8*J["um"]*1e-4; px=8*J["um"]/UM; st=UM/J["um"]; u=ct.url(J["scan"]); d=ct.shared(u); sh,c,_=ct.meta(u,d)
    if I!="0841": J["strips"]=J["scan"].split("/volumes/")[0]+"/segments/max-unroll-20261228-vctomo"; STARTS[:]=json.load(open("starts.json"))
    for l in open(lst).read().split("\n"):
        if not l.strip(): continue
        n,b,a,t0,t1=l.split(); b,a,t0,t1=map(float,(b,a,t0,t1)); W=int(np.ceil((b-a+.35)*1e4/UM/192)*192); W=max(W,384); m=(a+b)/2/n8; h=(t0+t1)/2/n8
        s=np.meshgrid(h+(np.arange(H)-H/2+.5)/px,m-(np.arange(W)-W/2+.5)/px,indexing="ij"); r0,r1,c0,c1=int(s[0].min())-2,int(s[0].max())+4,int(s[1].min())-2,int(s[1].max())+4; X=nodes(I,J,c0,c1,max(r0,0),r1); r0=max(r0,0); X=np.where(np.isfinite(X)&(np.abs(X)<1e5),X,np.nan)
        v=np.stack([ndi.map_coordinates(X[...,q],[s[0]-r0,s[1]-c0],order=1,mode="nearest") for q in range(3)],-1); f=np.nan_to_num(v,nan=float(np.nanmean(v))); N=np.cross(np.gradient(f,axis=0),np.gradient(f,axis=1)); N=ndi.gaussian_filter(N,(8,8,0)); N/=-np.linalg.norm(N,axis=-1,keepdims=True)-1e-9   # the corpus' N is a cross product in x y z, this one is in z y x: the other sense; so turned, N points to the reader, the core
        K=np.unique(np.concatenate([np.floor((v[::8,::8]+N[::8,::8]*q)/c).reshape(-1,3) for q in (-12,-6,0,6,12)]),axis=0); K=K[np.isfinite(K).all(1)].astype(int); K=np.unique((K[:,None]+np.array([[0,0,0],[1,0,0],[-1,0,0],[0,1,0],[0,-1,0],[0,0,1],[0,0,-1]])).reshape(-1,3),axis=0); ct.get(u,d,K,48); r=f"ct-{I}-plain"
        with mp.get_context("fork").Pool(12) as e: e.map(ct.plain,ct.blocks(d,r,K),chunksize=1)
        G=(r,v,N,None,sh,st); jobs=[(i,j) for i in range(0,H,96) for j in range(0,W,96)]; o=np.zeros((2*L+1,H,W),"u1")
        with mp.get_context("fork").Pool(12) as e:
            for (i,j),q in zip(jobs,e.imap(part,jobs)): o[:,i:i+96,j:j+96]=q
        np.save(f"{O}/{n}.npy",o); print(n,o.shape,"empty %.2f"%(o[L]==0).mean(),"mean by layer"," ".join("%.0f"%q[q>0].mean() for q in o[::4]),"%.2f GB"%(ct.GOT[1]/1e9),flush=True)
def run(O,ck):
    F=sorted(f for f in os.listdir(O) if f.endswith(".npy")); C=[np.load(f"{O}/{f}") for f in F]; I=os.path.abspath("../ink/root"); S=subprocess.run(["find",I,"-name","inksdk","-type","f"],capture_output=True,text=True).stdout.split()[0]; X=[]; at=[]
    for i,c in enumerate(C):
        for k,t in enumerate(T):
            q=t(c)
            for y in range(0,H-383,192):
                for x in range(0,c.shape[2]-383,192): X.append(np.ascontiguousarray(q[:,y:y+384,x:x+384])); at.append((i,k,y,x))
    n=len(X); g=int(np.ceil(n**.5)); V=np.zeros((17,-(-n//g)*384,g*384),"u1")
    for i,w in enumerate(X): V[:,i//g*384:i//g*384+384,i%g*384:i%g*384+384]=w
    print(len(F),"scraps,",n,"windows, volume",V.shape,flush=True); t=time.time(); E=dict(os.environ,NWC_MCC=I+"/n/mcc/mcc",NWC_CACHE=os.path.abspath("nwccache"),NWC_TUNE="0",NWC_SEARCH="cached",NWC_BACKEND="gpu",MCUDA_BACKEND="gpu")
    with tempfile.TemporaryDirectory(dir=".") as D:
        V.tofile(D+"/v.u8"); r=subprocess.run([S,"run","ink_9um@reader-v3","--ckpt",ck,"--vol",D+"/v.u8",*map(str,V.shape),"--dir","f","--crop","384","--cstride","384","--batch","4","--out",D,"--float"],capture_output=True,text=True,env=E); print((r.stdout+r.stderr)[-600:],"%.0f s"%(time.time()-t)); assert r.returncode==0; A=np.fromfile(D+"/forward.f32","f4").reshape(V.shape[1:])
    e=np.sin(np.pi*(np.arange(384)+.5)/384); w=np.outer(e,e)**2+1e-4; lo=lambda p:np.log(np.clip(p,.002,.998)/(1-np.clip(p,.002,.998))); R=[np.zeros((4,H,c.shape[2])) for c in C]; Z=[np.zeros((4,H,c.shape[2])) for c in C]
    for i,(a,k,y,x) in enumerate(at): q=lo(np.nan_to_num(A[i//g*384:i//g*384+384,i%g*384:i%g*384+384])); R[a][k,y:y+384,x:x+384]+=q*w; Z[a][k,y:y+384,x:x+384]+=w
    np.savez_compressed(O+"/ans.npz",**{F[a][:-4]:np.stack([T[k](R[a][k]/Z[a][k]) for k in range(4)]).astype("f2") for a in range(len(F))})
def say(O,*lst):
    A=np.load(O+"/ans.npz"); B={}; out=[]
    for f in lst:
        for l in open(f): B.update({l.split()[0]:[float(v) for v in l.split()[1:]]}) if l.strip() else 0
    for n in A.files:
        q=A[n].astype("f4"); W=q.shape[2]; b,a,t0,t1=B[n]; hh,ww=(t1-t0)*1e4/UM/2+30,(b-a)*1e4/UM/2; s=np.s_[:,int(H/2-hh):int(H/2+hh),int(max(W/2-ww,0)):int(W/2+ww)]; q=q[s]; m=q.mean(0); k=m>-.4; g=~ndi.binary_dilation(k,iterations=12)
        if k.sum()<2000 or g.sum()<2000: print(n,"too little ink"); continue
        z=q[:,k].mean(1)-q[:,g].mean(1); r=[np.corrcoef(q[0].ravel(),q[j].ravel())[0,1] for j in (1,2,3)]; out.append((n,*z)); print(f"{n:14s} strokes {k.mean():.3f}; strength "," ".join(f"{NAMES[j]} {z[j]:5.2f}" for j in range(4)),"| upright less turned %+.2f, not mirrored less mirrored %+.2f"%(z[0]-z[1],(z[0]+z[1]-z[2]-z[3])/2),"| r with as laid %.2f %.2f %.2f"%tuple(r))
    for p in sorted({o[0].split("-")[0] for o in out}):
        d=np.array([o[1]-o[2] for o in out if o[0].split("-")[0]==p]); print(f"{p}: {len(d)} scraps, as laid less turned: mean {d.mean():+.3f}, sd {d.std(ddof=1) if len(d)>1 else 0:.3f}, over 0 in {np.mean(d>0):.2f}")
if __name__=="__main__": {"cut":cut,"run":run,"say":say}[sys.argv[1]](*sys.argv[2:])
