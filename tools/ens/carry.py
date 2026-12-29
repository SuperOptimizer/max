"""carry.py STRIPDIR UM SET.zarr WIN.lst OUT FACE: hand labels (volumes in an older surface's place) carried over onto our own strip of the same scroll, and piece by piece the question whether they lie on the right sheet. Rule, written on 27 December 2026 before the first number:
 1. Place. Every 4 voxels of our strip, along its smoothed normal from -14 to +14 voxels of the scan, the run of labelled voxels nearest to the face (value 2, blank by place, is not a label). (Changed before the first number, on the word of the strips' maker: our strips run inside the sheet, a turn may be 13 voxels away.) FACE is where the strip's own labels lie along that normal (face.py), the papyrus' face. Taken where the run's middle lies within 5 voxels of the face, no more than 2 from the mean of its surroundings (.3 mm), and the two sheets run the same way (the distance changes by less than tan 20 degrees). Everywhere else: unknown, not blank.
 2. Sheet. In pieces of 5 mm the label against the mean of V3, V4 and Studio on the strip's core side: correlation, best over shifts of up to .4 mm in the plane; the same against the strip's own next turns before and behind (found in the volume, 8 to 48 voxels along the normal). Chance: the same label pieces against 40 other pieces of the readers' map, best over the same shifts; its 95 % quantile, at least .25, is the bar.
    OWN: own turn over the bar and at least .10 over both neighbours: taken. NEXT: a neighbour over the bar by .10 and at least .15 over the own: dropped here and counted (moved only if the pieces round it say the same turn). OPEN: anything else: unknown, counted.
    A piece without ink (under 1 % of it) or with under a quarter of its cells known cannot be judged: taken only if at least two judged pieces within 10 mm say OWN and none says NEXT.
 3. Shift. A shift is used only if it is 2 pixels (.07 mm) or more and the median of the OWN pieces within 10 mm (three at least) is within 1.5 pixels of it.
STRIPDIR: geo/s.xyz.npy (rows, columns, z y x in cells of 2 voxels: voxel = 2 v - .5), geo/s.g.npy (grade: 2 likely, 3 trusted) and maps/*.parquet (tools/atlas/ink.py). WIN.lst: the training windows of the label (their matrices bring it onto the strip's scan).
The readers learnt from some of these hand labels: their agreement shows the place, not the ink."""
import sys,os,json,glob; os.environ["OMP_NUM_THREADS"]="2"
import numpy as np,pyarrow.parquet as pq; from scipy import ndimage as nd; from scipy.spatial import cKDTree
B,UM,D,WIN,OUT=sys.argv[1:6]; UM=float(UM); FACE=float(sys.argv[6]); SET=os.path.basename(D)
from functools import lru_cache
@lru_cache(4)
def meta(d):
    import numcodecs
    J=json.load(open(d+"/.zarray")); return np.array(J["chunks"]),numcodecs.get_codec(J["compressor"])
@lru_cache(500)
def chunk(d,k):
    n,z=meta(d); f=d+"/"+".".join(map(str,k)); return np.frombuffer(z.decode(open(f,"rb").read()),np.uint8).reshape(n) if os.path.exists(f) else None
def sample(d,p):   # u8 zarr v2 at the nearest voxel
    n=meta(d)[0]; q=np.rint(p).astype(np.int64); c=q//n; key=c@np.array([1<<40,1<<20,1]); o=np.argsort(key,kind="stable"); st=np.r_[np.unique(key[o],return_index=True)[1],len(o)]; out=np.zeros(len(p),np.uint8)
    for a,b in zip(st[:-1],st[1:]):
        I=o[a:b]; k=c[I[0]]; v=chunk(d,tuple(k.tolist()))
        if v is not None: r=q[I]-k*n; out[I]=v[r[:,0],r[:,1],r[:,2]]
    return out
W=[l.split() for l in open(WIN) if l.split()[7].endswith("/"+SET)]; cen=np.array([[float(v)+float(l[3])/2 for v in l[:3]] for l in W]); half=float(W[0][3])/2; M=np.array([[float(v) for v in l[8:20]] for l in W]).reshape(-1,3,4); T=cKDTree(cen)
X=np.load(B+"/geo/s.xyz.npy",mmap_mode="r"); G=np.load(B+"/geo/s.g.npy",mmap_mode="r"); H,L=G.shape; C=np.asarray(X[::4,::4],"f4")*2-.5; ok=np.isfinite(C).all(-1)&(np.asarray(G[::4,::4])>0); d=np.full(ok.shape,1e9,"f4"); d[ok]=T.query(C[ok],p=np.inf,distance_upper_bound=half+60,workers=4)[0]; near=d<half+60; inn=d<half+4; print("strip nodes in labelled windows",inn.sum()*16,"and round them",near.sum()*16,flush=True)
r,c=np.nonzero(near); R=(r[:,None]*4+np.repeat(np.arange(4),4)).ravel(); K=(c[:,None]*4+np.tile(np.arange(4),4)).ravel(); k=(R<H)&(K<L); key=np.sort(R[k].astype(np.int64)*L+K[k]); R,K=key//L,key%L   # nodes round the labels, for the neighbours' search
P=np.empty((len(key),3),"f4"); g=np.empty(len(key),np.uint8)
for q in np.unique(R): k=R==q; P[k]=np.asarray(X[q])[K[k]]*2-.5; g[k]=np.asarray(G[q])[K[k]]
k=np.isfinite(P).all(1)&(g>=2); R,K,P=R[k],K[k],P[k]; T3=cKDTree(P); print("nodes of grade 2 and 3 there",len(P),flush=True)
u=UM/9.362*4; need=np.zeros(L//64+2,bool); need[K//64]=True; RM=np.zeros((2*H,2*L),np.uint8); nt=0; hit=lambda l,w: need[max(int(l/u/2)//64,0):int((l+w)/u/2)//64+1].any()
KEEP=OUT+".readers.npy"
if os.path.exists(KEEP): RM=np.load(KEEP); nt=-1
for f in sorted(glob.glob(B+"/maps/*.parquet")) if nt==0 else []:
    t=pq.read_table(f,columns=["left","width"]).to_pydict()
    if not any(hit(l,w) for l,w in zip(t["left"],t["width"])): continue
    for bt in pq.ParquetFile(f).iter_batches(8,columns=["top","left","width","mask","v3_core","v4_core","st_core"]):
        for q in bt.to_pylist():
            l,w,t=q["left"],q["width"],q["top"]
            if not hit(l,w): continue
            m=np.frombuffer(q["mask"],"u1").reshape(-1,w)>0; v=np.mean([np.frombuffer(q[k],"u1").reshape(-1,w) for k in ("v3_core","v4_core","st_core")],0,dtype=np.float32); s=nd.uniform_filter(v*m,4)/np.maximum(nd.uniform_filter(m.astype("f4"),4),1e-3); a0=max(int(np.ceil(t/u)),0); a1=min(int((t+m.shape[0]-1)/u),2*H-1); b0=max(int(np.ceil(l/u)),0); b1=min(int((l+w-1)/u),2*L-1); y=np.rint(np.arange(a0,a1+1)*u-t).astype(int).clip(0,m.shape[0]-1); x=np.rint(np.arange(b0,b1+1)*u-l).astype(int).clip(0,w-1); z=np.where(m[np.ix_(y,x)],np.clip(np.rint(s[np.ix_(y,x)]),1,255),0).astype(np.uint8); e=RM[a0:a1+1,b0:b1+1]; e[z>0]=z[z>0]; nt+=1
np.save(KEEP,RM) if nt>0 else None; print("readers' tiles",nt,"read cells",(RM>0).sum(),flush=True)
PC=int(round(5000/(8*UM))); SH=int(round(400/(4*UM))); inm=np.zeros((H//PC+1,L//PC+1),bool); ii=np.argwhere(inn)*4; inm[ii[:,0]//PC,ii[:,1]//PC]=True; TT=np.arange(-14,15); HL=np.zeros((2*H,2*L),np.uint8); off=[]; cnt=np.zeros(5)
def nb(P0,n,own):   # the next turn on each side: row and column (nodes) of the strip there
    out=[]
    for s in (-1,1):
        rc=np.full((len(P0),2),-1,int); left=np.arange(len(P0))
        for t in range(8,49,3):
            if not len(left): break
            dd,i=T3.query(P0[left]+s*t*n[left],distance_upper_bound=6.5); h=np.isfinite(dd); h[h]&=np.abs(K[i[h]]-own[left[h]])>200; rc[left[h]]=np.stack([R[i[h]],K[i[h]]],1); left=left[~h]
        out.append(rc)
    return out
def ncc(A,ma,V):   # best correlation over shifts; V has SH cells more on every side
    best=(-9,0,0)
    for a in range(-SH,SH+1,2):
        for b in range(-SH,SH+1,2):
            v=V[SH+a:SH+a+A.shape[0],SH+b:SH+b+A.shape[1]]; m=ma&(v>0)
            if m.sum()<.6*ma.sum() or m.sum()<400: continue
            x=A[m]; y=v[m].astype("f4"); x=x-x.mean(); y=y-y.mean(); q=(x*x).sum()*(y*y).sum()
            if q>0:
                z=float((x*y).sum()/q**.5)
                if z>best[0]: best=(z,a,b)
    return best
pieces=[]
for pi,pj in np.argwhere(inm):
    r0,r1,c0,c1=pi*PC,min((pi+1)*PC,H),pj*PC,min((pj+1)*PC,L); e=6; R0,R1,C0,C1=max(r0-e,0),min(r1+e,H),max(c0-e,0),min(c1+e,L); x=np.asarray(X[R0:R1,C0:C1],"f4")*2-.5; gg=np.asarray(G[R0:R1,C0:C1]); F=np.isfinite(x).all(-1)&(gg>=2)
    if F.sum()<50 or min(F.shape)<20: continue
    w=nd.gaussian_filter(F.astype("f4"),1.5); S=np.stack([nd.gaussian_filter(np.where(F,x[...,i],0),1.5) for i in range(3)],-1)/np.maximum(w,1e-3)[...,None]; n=np.cross(np.gradient(S,axis=1),np.gradient(S,axis=0)); n/=np.maximum(np.linalg.norm(n,axis=-1,keepdims=True),1e-6); up=lambda a: np.stack([nd.zoom(a[...,i],(2,2),order=1,grid_mode=True,mode="nearest") for i in range(a.shape[-1])],-1); FF=np.kron(F,np.ones((2,2),bool)); Pp=up(np.where(F[...,None],x,S))[FF].astype("f8"); N=up(n)[FF].astype("f8"); N/=np.maximum(np.linalg.norm(N,axis=1,keepdims=True),1e-6); dd,wi=T.query(Pp,p=np.inf); good=dd<half; a=M[wi]; L0=np.zeros((len(TT),len(Pp)),np.uint8)
    for j,t in enumerate(TT): y=Pp+t*N; q=np.einsum("nij,nj->ni",a[:,:,:3],y)+a[:,:,3]; L0[j,good]=sample(D,q[good])
    k=(L0>0)&(L0!=2)
    if k.sum()<200: continue
    j=np.where(k,np.abs(TT-FACE)[:,None],99).argmin(0); has=k.any(0); hi=j.copy(); lo=j.copy(); idx=np.arange(len(Pp))   # the run nearest to the strip
    for _ in range(12): t=np.minimum(hi+1,28); hi=np.where(k[t,idx],t,hi); t=np.maximum(lo-1,0); lo=np.where(k[t,idx],t,lo)
    dist=np.where(has,(TT[hi]+TT[lo])/2,np.nan); val=np.zeros(len(Pp),"f4"); num=np.zeros(len(Pp))
    for t in range(29): b=(t>=lo)&(t<=hi)&has; val+=np.where(b,L0[t],0); num+=b
    val=val/np.maximum(num,1); im=lambda v,f=np.nan: (lambda o: (o.__setitem__(FF,v),o)[1])(np.full(FF.shape,f,"f4")); di,va=im(dist),im(val,0); hs=np.isfinite(di); w=lambda a,s: nd.gaussian_filter(np.where(hs,a,0),s)/np.maximum(nd.gaussian_filter(hs.astype("f4"),s),1e-3); sm=w(np.nan_to_num(di),4); gy,gx=np.gradient(sm); flat=np.hypot(gy,gx)/4<np.tan(np.radians(20)); k1=hs&(np.abs(di-FACE)<=5); k2=k1&(np.abs(di-sm)<=2); take=k2&flat; I=np.s_[(r0-R0)*2:(r1-R0)*2,(c0-C0)*2:(c1-C0)*2]; cnt+=[FF[I].sum(),hs[I].sum(),k1[I].sum(),k2[I].sum(),take[I].sum()]; off.append(di[I][hs[I]])
    A=va[I]/255; ma=take[I]; HL[r0*2:r1*2,c0*2:c1*2]=np.where(ma,np.clip(np.rint(va[I]),1,255),0)
    ink=float((A[ma]>.5).mean()) if ma.any() else 0; kn=float(ma.mean()); rec=dict(r=int(pi),c=int(pj),known=kn,ink=ink,cells=int(ma.sum()),d=float(np.median(di[I][ma])) if ma.any() else 0.)
    if kn>=.25 and .01<=ink<=.6:
        AA=nd.gaussian_filter(A*ma,1.5)/np.maximum(nd.gaussian_filter(ma.astype("f4"),1.5),1e-3); V=np.pad(RM[max(r0*2-SH,0):r1*2+SH,max(c0*2-SH,0):c1*2+SH],((max(SH-r0*2,0),max(r1*2+SH-2*H,0)),(max(SH-c0*2,0),max(c1*2+SH-2*L,0)))); rec["own"]=ncc(AA,ma,V); rec["A"]=(AA,ma); rec["V"]=V
        own=np.tile(np.repeat(np.arange(C0,C1),2),(FF.shape[0],1))[FF]
        for nm,rc in zip(("before","behind"),nb(Pp,N,own)):
            v=np.zeros(len(Pp),np.uint8); h=rc[:,0]>=0; v[h]=RM[rc[h,0]*2,rc[h,1]*2]; Vn=np.zeros(FF.shape,np.uint8); Vn[FF]=v; Q=np.pad(Vn,SH)[(r0-R0)*2:(r1-R0)*2+2*SH,(c0-C0)*2:(c1-C0)*2+2*SH]; rec[nm]=ncc(AA,ma,Q); rec[nm+"_col"]=float(np.median(rc[h,1])) if h.any() else -1.; rec[nm+"_seen"]=float(((Q[SH:-SH,SH:-SH]>0)&ma).sum()/max(ma.sum(),1))
    pieces.append(rec)
print("pieces",len(pieces),"with ink to judge",sum("own" in p for p in pieces),"| cells of the strip there, a label within 14 voxels, within 5 of the face, in line with its surroundings, same way:",cnt.astype(int),flush=True); off=np.concatenate(off); print("distance label - strip, voxels: 5 25 50 75 95 %",np.percentile(off,[5,25,50,75,95]))
J=[p for p in pieces if "own" in p]; rg=np.random.default_rng(27); ch=[]
for p in J:
    far=[q for q in J if abs(q["c"]-p["c"])>3 or abs(q["r"]-p["r"])>2]
    for i in rg.permutation(len(far))[:40]:
        V=far[i]["V"]; A,m=p["A"]
        if V.shape==(A.shape[0]+2*SH,A.shape[1]+2*SH): z=ncc(A,m,V)[0]; ch+=[z] if z>-9 else []
bar=max(.25,float(np.quantile(ch,.95))) if ch else .25; print("chance: n",len(ch),"median %.3f, 95 %% %.3f; bar %.3f"%(np.median(ch or [0]),np.quantile(ch or [0],.95),bar))
for p in J:
    o,a,b=p["own"][0],p["before"][0],p["behind"][0]; m=max(a,b); p["say"]="OWN" if o>bar and o>=m+.1 else "NEXT" if m>bar+.1 and m>=o+.15 else "OPEN"
for p in pieces:
    q=[x for x in J if np.hypot(x["r"]-p["r"],x["c"]-p["c"])*5<=10 and x is not p]
    if "own" not in p: p["say"]="own by its neighbours" if sum(x["say"]=="OWN" for x in q)>=2 and not any(x["say"]=="NEXT" for x in q) else "not judged"
    elif p["say"]=="OWN":
        s=np.array([x["own"][1:] for x in q if x["say"]=="OWN"]); v=np.array(p["own"][1:]); p["shift"]=[int(t) for t in v] if len(s)>=3 and np.hypot(*v)>=2 and np.hypot(*(np.median(s,0)-v))<=1.5 else [0,0]
ar=(4*UM/1e4)**2; print("%-24s %6s %9s %9s"%("verdict","pieces","cm2","ink cm2"))
for s in ("OWN","own by its neighbours","NEXT","OPEN","not judged"): v=[p for p in pieces if p["say"]==s]; print("%-24s %6d %9.2f %9.2f"%(s,len(v),sum(p["cells"] for p in v)*ar,sum(p["cells"]*p["ink"] for p in v)*ar))
f=lambda p,k: "%5.2f(%+d,%+d)"%p[k] if p[k][0]>-9 else "   none      "
w=open(OUT+".tsv","w"); print("row\tcol\tcm2\tink\tdistance\town\tbefore\tbehind\tcol before\tcol behind\tverdict\tshift",file=w)
for p in sorted(pieces,key=lambda p:(p["c"],p["r"])): print(p["r"]*PC,p["c"]*PC,"%.3f"%(p["cells"]*ar),"%.3f"%p["ink"],"%.1f"%p["d"],*([f(p,"own"),f(p,"before"),f(p,"behind"),int(p["before_col"]),int(p["behind_col"])] if "own" in p else ["-"]*5),p["say"],p.get("shift","-"),sep="\t",file=w)
cc=np.flatnonzero(HL.any(0)); a,b=int(cc.min()),int(cc.max())+1; np.savez_compressed(OUT+".npz",hand=HL[:,a:b],readers=RM[:,a:b],col0=a,pc=PC,pieces=json.dumps([{k:v for k,v in p.items() if k not in("A","V")} for p in pieces]),bar=bar,um=UM); print("CARRIED",OUT,HL[:,a:b].shape)
