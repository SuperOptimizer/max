"""faults.py pick SETS.. | need | at | count: where our 3D nets and the three teachers part on ground we train on (docs/ink-train.md, "Where our nets and the teachers part"). In a working folder:
pick: windows.tsv, windows of 2.46 mm drawn by lot over the nodes of the inked sheets in the training's windows (soft/ensbig), R by area, H where a hand label lies too; clear of the held-out boxes by clear.py's rule and under the reserved bar
need: c0/SCAN.txt and fetch.tsv (chunks of level 0) and the coarse level's boxes fetched; at: the lists for infer --at; count: pts/WINDOW.npz, a raster of .05 mm on each sheet in the window: the three teachers, both nets, the hand label, the scan, the lines' directions"""
import sys,os,re,json,glob,functools,numpy as np,scipy.ndimage as ndi
H0=os.path.expanduser("~").replace("\\","/")+"/"; I=H0+"ink/"; EB=I+"ph2/soft/ensbig/"; MP=H0+"labels/out/maps3/"; LB=H0+"labels/set/"
sys.path[:0]=[I+"ph2/soft",I+"max/tools"]; os.environ.setdefault("VOLGET",os.getcwd().replace("\\","/")+"/ct")
FWD={"P172","P172b","PHerc1585p","PHerc1592p"}
HAND={"P139r":"pherc0139-org9.zarr","P9b":"pherc0009b-studio.zarr","P814":"pherc0814-studio.zarr","P1667":"pherc1667-org.zarr"}
def scans():
    S={}
    for l in open(I+"ph2/big/win-big.tsv"):
        f=l.rstrip().split("\t"); n=re.search(r"/(20\d{12})-",f[1])[1]; S[f"{f[0][4:]}.{n}"]=(f[1],float(f[2]),float(f[6]),np.array(f[7:19],float).reshape(3,4))
    return S
sheet=functools.lru_cache(24)(lambda s,k:(lambda q:(q["p"].astype(np.float64),q["at"]))(np.load(f"{EB}{s}/{k}.npz")))
@functools.lru_cache(8)
def own(s,k):
    """the sheet's own nodes, in the labels' voxels"""
    import ens1; d=ens1.SET[s][0]; d=d if ":" in d else ens1.H+d; return ens1.mesh(f"{d}/{k}"),1/json.load(open(f"{d}/{k}/meta.json"))["scale"][0]
def near(s,k,at,shape):
    m,st=own(s.split(".")[0],k); r=max(1,int(round(9/st))); m=m[::r,::r]; i,j=int(at[3]),int(at[4]); m=m[i:i+shape[0],j:j+shape[1]]; o=np.full((*shape,3),np.nan); o[:m.shape[0],:m.shape[1]]=m; return o
def zread(f,o,d):
    from zr import read
    sh=np.array(json.load(open(f+"/.zarray"))["shape"]); o=np.array(o,int); d=np.array(d,int); out=np.zeros(d,np.uint8); a=np.maximum(o,0); e=np.minimum(o+d,sh)
    if (e>a).all(): out[tuple(slice(*v) for v in zip(a-o,e-o))]=read(f,*[int(v) for v in a],*[int(v) for v in e-a])
    return out
def boxes(): return [(np.array(b[:6],float),float(b[6]),b[7]) for b in (l.split() for l in open(I+"ph2/big/mix.boxes")) if len(b)==8]
def held(scan,um,lo,hi,B): return any(n in scan and (lo<v[3:]+2500/u).all() and (hi>v[:3]-2500/u).all() for v,u,n in B)
def pick(sets,NR=int(os.environ.get("NR","24")),NH=int(os.environ.get("NH","16"))):
    S=scans(); B=boxes(); from reserved import table; T=table(I+"max/data/reserved.tsv"); done={l.split("\t")[1] for l in open(os.environ.get("WIN","windows.tsv"))} if os.path.exists("windows.tsv") else set(); F=open("windows.tsv","a",newline="\n")
    for s in sets:
        if s in done or not os.path.isdir(EB+s): print(s,"left out"); continue
        G=np.random.default_rng([26,*s.encode()]); scan,um,lab,A=S[s]; fine=um<4; us=4*um if fine else um; K=[os.path.basename(f)[:-4] for f in sorted(glob.glob(EB+s+"/s*.npz"))]; P=[]
        for k in K:
            p,at=sheet(s,k); ij=np.argwhere(np.isfinite(p).all(-1)); n=max(1,int(len(ij)*(at[6]/20)**2/4)); P.append(np.c_[np.full(n,K.index(k)),ij[G.integers(0,len(ij),n)]])   # (nodes by area)
        P=np.concatenate(P); P=P[G.permutation(len(P))]; got={"R":[],"H":[]}; h=128*9.6/us; tried=0
        for m in ("R","H") if s.split(".")[0] in HAND else ("R",):
            for a,i,j in P[::1 if m=="R" else -1]:
                if len(got[m])>=(NR if m=="R" else NH): break
                k=K[a]; p,at=sheet(s,k); c=p[i,j]; lo,hi=(c-h)*(4 if fine else 1),(c+h)*(4 if fine else 1); bar=T[re.search(r"/(20\d{12})-",scan)[1]][1]
                if held(scan,um,lo,hi,B) or (bar is not None and hi[2 if False else 0]>=bar) or any((np.abs(c-q)<h).all() for q in got["R"]+got["H"]): continue
                if m=="H":
                    tried+=1
                    if tried>4000: break
                    q=near(s,k,at,p.shape[:2])[i,j]; L=zread(LB+HAND[s.split(".")[0]],q-24,(48,)*3)
                    if (L>127).sum()<200 or ((L==1)|((L>2)&(L<14))).sum()<200: continue
                got[m].append(c); F.write("\t".join([f"{m}{len(got[m]):02d}",s,scan,"%.3f"%um,*("%.1f"%v for v in c)])+"\n"); F.flush()
        print(s,{m:len(v) for m,v in got.items()},"tried",tried,flush=True)
def rows(): return [l.rstrip().split("\t") for l in open(os.environ.get("WIN","windows.tsv"))]
def need(only=""):
    import threading; sys.path.insert(0,I+"ph1"); import winget,volget as V; from concurrent.futures import ThreadPoolExecutor as TP; import collections
    Z=collections.defaultdict(set); vol={}; J=[]
    for w,s,scan,um,z,y,x in rows():
        if only and only not in s: continue
        c=np.array([z,y,x],float); um=float(um); fine=um<4; us=4*um if fine else um; h=128*9.6/us+4; v=vol.setdefault(scan,V.Vol(scan,2 if fine else 0)) if not scan.startswith("aws:") else None; o=np.floor(c-h).astype(int); J.append((v,np.maximum(o-32,0),int(2*h)+66))
        if fine:
            a=np.maximum(np.floor((c-h)*4).astype(int)-32,0)//128; b=(np.ceil((c+h)*4).astype(int)+32)//128
            for k in np.ndindex(*(b-a+1)): Z[scan].add(tuple(int(u) for u in a+k))
    with TP(12) as p: list(p.map(lambda t:t[0].need(t[1],np.array([t[2]]*3)),J))
    print("coarse",V.GOT[0]/1e9,"GB",flush=True); os.makedirs("c0",exist_ok=True); F=open("fetch.tsv","w",newline="\n")
    for s,k in Z.items(): f="c0/"+re.search(r"/(20\d{12})-",s)[1]+".txt"; np.savetxt(f,np.array(sorted(k)),"%d"); F.write(f"{s}\t{f}\n"); print(s,len(k),"fine chunks",flush=True)
def at():
    import collections; D=collections.defaultdict(list); R=collections.defaultdict(list)
    for w,s,scan,um,z,y,x in rows():
        us=float(um)*(4 if float(um)<4 else 1); c=np.array([z,y,x],float)-127.5*9.6/us; D[scan].append("%.3f %.3f %.3f"%tuple(c)); R[scan].append((s,w,um))
    os.makedirs("at",exist_ok=True); F=open("scans.tsv","w",newline="\n")
    for k,v in D.items(): n=k.split("/")[-1]; open(f"at/{n}.at","w",newline="\n").write("\n".join(v)+"\n"); F.write(f"{n}\t{R[k][0][2]}\n")
def line(a,q,s=6):
    a=a.astype(np.float32); m=ndi.gaussian_filter(q.astype(np.float32),8); a=np.where(q,a,ndi.gaussian_filter(np.where(q,a,0),8)/np.maximum(m,.02)); y=ndi.gaussian_filter(a,1.2,order=(1,0)); x=ndi.gaussian_filter(a,1.2,order=(0,1)); yy,xx,xy=[ndi.gaussian_filter(v*q,s) for v in (y*y,x*x,x*y)]
    return ((np.degrees(.5*np.arctan2(2*xy,xx-yy))+90)%180).astype(np.float32),(np.sqrt((xx-yy)**2+4*xy**2)/np.maximum(xx+yy,1e-6)).astype(np.float32)
def raws():
    """windows.tsv of each infer --raw folder: which file holds which window, by its corner"""
    R={}
    for net in ("n24","n96"):
        for f in glob.glob(f"raw/{net}/*/windows.tsv"):
            for l in open(f):
                t=l.split(); R.setdefault((net,f.replace("\\","/").split("/")[2]),[]).append(t)
    return R
def count1(a):
    r,R=a; w,s,scan,um,z,y,x=r; n=scan.split("/")[-1]; o=f"pts/{s}.{w}.npz"
    if os.path.exists(o): return o,0
    c=np.array([z,y,x],float); um=float(um); fine=um<4; us=4*um if fine else um; a0=c-127.5*9.6/us; V={}
    for net in ("n24","n96"):
        f=None
        for t in R.get((net,n),[]):
            z0=np.array(t[3:6],float)
            if np.abs(z0-a0).max()<2: f=(f"raw/{net}/{n}/{t[0]}.{t[1]}.{t[2]}.u8",z0)
        if f is None and net=='n24' and ('n96',n) in R: V[net]=None; continue   # (the fine scan was not fetched for this window: this net is left out there)
        if f is None: return o,-1
        g=np.fromfile(f[0],np.uint8).reshape(256,256,256); V[net]=(np.where(g>0,1/(1+np.exp(-(g.astype(np.float32)-128)/16)),0).astype(np.float32),f[1])
    import volget as X
    h=128*9.6/us; bo=np.floor(c-h).astype(int); bd=int(2*h)+2; f=f"tmp-{os.getpid()}.raw"; import subprocess; lv=2 if fine else 0
    b=np.maximum(bo,0); r_=subprocess.run([I+"max/out/box.exe",f"ct/{n}/{lv}",*map(str,b),*[str(bd)]*3,f],capture_output=True,text=True)
    if r_.returncode: raise SystemExit(r_.stderr)
    ct=np.fromfile(f,np.uint8).reshape(bd,bd,bd).astype(np.float32); os.unlink(f); out=[]
    hv=104*9.6/us; st0=s.split(".")[0]
    for g in sorted(glob.glob(EB+s+"/s*.npz")):
        k=os.path.basename(g)[:-4]; p,at=sheet(s,k); ok=np.isfinite(p).all(-1); ins=ok&(np.abs(np.nan_to_num(p,nan=1e9)-c)<hv).all(-1)
        if ins.sum()<12: continue
        i,j=np.nonzero(ins); i0,i1,j0,j1=max(i.min()-3,0),min(i.max()+4,p.shape[0]),max(j.min()-3,0),min(j.max()+4,p.shape[1]); q=p[i0:i1,j0:j1]; k0=ok[i0:i1,j0:j1]; wt=np.maximum(ndi.gaussian_filter(k0.astype(float),1.2),.02)[...,None]; e=np.stack([ndi.gaussian_filter(np.where(k0,q[...,d],0),1.2) for d in range(3)],-1)/wt; N=np.cross(np.gradient(e,axis=0),np.gradient(e,axis=1)); N/=np.maximum(np.linalg.norm(N,axis=-1,keepdims=True),1e-9); N*=1 if st0 in FWD else -1   # towards the core: the written side
        u=max(1,int(round(at[6]*us/9.36/5))); ii=np.arange(0,(q.shape[0]-1)*u)/u; jj=np.arange(0,(q.shape[1]-1)*u)/u; Y,Xx=np.meshgrid(ii,jj,indexing="ij"); up=lambda v:ndi.map_coordinates(np.nan_to_num(v),[Y,Xx],order=1); good=ndi.map_coordinates(k0.astype(np.float32),[Y,Xx],order=1)>.999; Q=np.stack([up(q[...,d]) for d in range(3)],-1); M=np.stack([up(N[...,d]) for d in range(3)],-1); good&=(np.abs(Q-c)<hv).all(-1)
        if good.sum()<200: continue
        E={}
        for net,q_ in V.items():
            if q_ is None: E[net]=np.full(Q.shape[:2],np.nan,np.float32); E[net+'d']=np.zeros(Q.shape[:2],int); continue
            v,z0=q_; L=np.stack([ndi.map_coordinates(v,((Q+M*d*9.6/us-z0)*us/9.6).transpose(2,0,1),order=1) for d in range(-7,8)]); L=(L[:-2]+L[1:-1]+L[2:])/3; E[net]=L.max(0); E[net+"d"]=L.argmax(0)-6
        P=np.stack([ndi.map_coordinates(ct,(Q+M*d*9.36/us-b).transpose(2,0,1),order=1) for d in range(-12,13)]); E["ct"]=P[13:17].mean(0); E["prof"]=P[::2].astype(np.uint8)
        px=at[5]; py,pxx=((at[3]+i0+Y)*px,(at[4]+j0+Xx)*px); ly,lx=int(py.min())-8,int(pxx.min())-8; ly,lx=max(ly,0),max(lx,0)
        with np.load(f"{MP}{st0}/{k}.npz") as mz:
            for t in ("v3","v4","st"): m=mz[t+("" if st0 in FWD else "r")][ly:int(py.max())+9,lx:int(pxx.max())+9]; m=np.pad(m,((0,max(0,int(py.max())+9-ly-m.shape[0])),(0,max(0,int(pxx.max())+9-lx-m.shape[1])))); r0=ndi.uniform_filter((m>0).astype(np.float32),5); v=ndi.uniform_filter(np.where(m>0,(m.astype(np.float32)-1)/254,0),5)/np.maximum(r0,1e-3); E[t]=ndi.map_coordinates(v,[py-ly,pxx-lx],order=1); good&=ndi.map_coordinates(r0,[py-ly,pxx-lx],order=1)>.9
        E["hand"]=np.zeros(good.shape,np.uint8)
        if st0 in HAND:
            m=near(s,k,at,p.shape[:2])[i0:i1,j0:j1]; mk=np.isfinite(m).all(-1); lm=np.stack([up(m[...,d]) for d in range(3)],-1); lg=good&(ndi.map_coordinates(mk.astype(np.float32),[Y,Xx],order=1)>.999); gi=np.cross(np.gradient(np.nan_to_num(m),axis=0),np.gradient(np.nan_to_num(m),axis=1)); gi/=np.maximum(np.linalg.norm(gi,axis=-1,keepdims=True),1e-9); ln=np.stack([up(gi[...,d]) for d in range(3)],-1)
            if lg.any():
                lo=np.floor(lm[lg].min(0)).astype(int)-9; hi=np.ceil(lm[lg].max(0)).astype(int)+10
                if np.prod(hi-lo)<4e8:
                    L=zread(LB+HAND[st0],lo,hi-lo); a_=np.zeros(good.shape,np.uint8); a_b=a_.copy()
                    for d in range(-6,7): t=np.rint(lm+ln*d-lo).astype(int); t=np.clip(np.where(lg[...,None],t,0),0,np.array(L.shape)-1); v=np.where(lg,L[t[...,0],t[...,1],t[...,2]],0); a_|=v>127; a_b|=(v==1)|((v>2)&(v<14))
                    E["hand"]=np.where(a_>0,2,np.where(a_b>0,1,0)).astype(np.uint8)
        for t in ("ct","n24","n96"): E["a_"+t],E["c_"+t]=line(E[t]*(1 if t=="ct" else 100),good)
        out.append({t:(v[:,good] if v.ndim==3 else v[good]) for t,v in E.items()}|dict(sheet=np.full(good.sum(),int(k[1:]) if k[1:].isdigit() else 0,np.int32),pos=Q[good].astype(np.float32),ij=np.argwhere(good).astype(np.int16),mm=np.full(good.sum(),at[6]*us/u/1000,np.float32)))
    if not out: return o,0
    os.makedirs("pts",exist_ok=True); np.savez_compressed(o+".t.npz",**{t:np.concatenate([v[t] for v in out],-1 if t=="prof" else 0) for t in out[0]}); os.replace(o+".t.npz",o); return o,sum(len(v["ct"]) for v in out)
if __name__=="__main__":
    m=sys.argv[1]
    if m=="pick": pick(sys.argv[2:])
    elif m=="need": need(*sys.argv[2:3])
    elif m=="at": at()
    elif m=="count":
        from concurrent.futures import ProcessPoolExecutor; R=raws()
        with ProcessPoolExecutor(int(os.environ.get("P","4"))) as e:
            for o,n in e.map(count1,[(r,R) for r in rows()]): print(o,n,flush=True)
