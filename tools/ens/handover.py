"""handover.py CARRIED.npz STRIPDIR LABDIR OUTDIR FACE [--no-shift]: hand labels carried onto our strip (carry.py) put over the readers' answers in the strip's own label volumes (LABDIR/*-zZ-yY-xX.zarr, u8 1 + 254 p, stretched or not; 2 is blank by place). Where a taken piece has a hand label the voxels of the face there get it, ink and blank alike; round it the readers stay; nothing is labelled that was unknown.
A shift: the middle (median) of the shifts of the OWN pieces within 10 mm, three at least that lie within 1.5 pixels of it on average; used from 2 pixels (.07 mm) on. Taken are the pieces OWN and own by their neighbours.
Says how often hand and readers contradict each other strongly (hand ink where the readers say under .05, hand blank where they say over .5): there the hand wins"""
import sys,os,re,glob,json,numpy as np,numcodecs; from scipy import ndimage as nd; from scipy.spatial import cKDTree
IN,B,LAB,OUT,FACE=sys.argv[1:5]+[float(sys.argv[5])]; X=np.load(B+"/geo/s.xyz.npy",mmap_mode="r"); G=np.load(B+"/geo/s.g.npy",mmap_mode="r"); H,L=G.shape
z=np.load(IN); h=z["hand"]; a0=int(z["col0"]); PC=int(z["pc"]); J=json.loads(str(z["pieces"])); own=[p for p in J if p["say"]=="OWN"]; W=np.zeros_like(h); moved=0
for p in J:
    if p["say"] not in ("OWN","own by its neighbours"): continue
    s=np.array([q["own"][1:] for q in own if np.hypot(q["r"]-p["r"],q["c"]-p["c"])*5<=10],float); d=(0,0)
    if len(s)>=3 and "--no-shift" not in sys.argv: m=np.median(s,0); d=tuple(int(v) for v in np.rint(m)) if np.hypot(*m)>=2 and np.hypot(*(s-m).T).mean()<=1.5 else d
    moved+=d!=(0,0); r,c=np.nonzero(h[p["r"]*PC*2:(p["r"]+1)*PC*2,max(p["c"]*PC*2-a0,0):(p["c"]+1)*PC*2-a0]); r+=p["r"]*PC*2; c+=max(p["c"]*PC*2-a0,0); y,x=r+d[0],c+d[1]; k=(y>=0)&(y<W.shape[0])&(x>=0)&(x<W.shape[1]); W[y[k],x[k]]=h[r[k],c[k]]
r,c=np.nonzero(W); print("taken cells",len(r),"pieces moved",moved); near=nd.binary_dilation(W>0,iterations=4); r0,r1=max(r.min()//2-8,0),min(r.max()//2+9,H); P=[];V=[]
for q in np.unique((c+a0)//2//256):
    ca,cb=max(q*256-8,0),min(q*256+264,L); x=np.asarray(X[r0:r1,ca:cb],"f4")*2-.5; F=np.isfinite(x).all(-1)&(np.asarray(G[r0:r1,ca:cb])>=1); w=nd.gaussian_filter(F.astype("f4"),1.5); S=np.stack([nd.gaussian_filter(np.where(F,x[...,i],0),1.5) for i in range(3)],-1)/np.maximum(w,1e-3)[...,None]; n=np.cross(np.gradient(S,axis=1),np.gradient(S,axis=0)); n/=np.maximum(np.linalg.norm(n,axis=-1,keepdims=True),1e-6); up=lambda a: np.stack([nd.zoom(a[...,i],(2,2),order=1,grid_mode=True,mode="nearest") for i in range(3)],-1); x,n,F2=up(np.where(F[...,None],x,S)),up(n),np.kron(F,np.ones((2,2),bool)); o=ca*2-a0; i0=max(8 if q else 0,0)
    cols=np.arange(2*ca,2*cb)-a0; ok=(cols>=0)&(cols<W.shape[1])&((np.arange(2*ca,2*cb)//2)//256==q); m=F2&ok[None]; m[:,ok]&=near[r0*2:r1*2][:,cols[ok]]; i,j=np.nonzero(m); P.append(x[i,j]+FACE*n[i,j]); V.append(W[i+r0*2,cols[j]])
P,V=np.concatenate(P),np.concatenate(V); T=cKDTree(P); os.makedirs(OUT,exist_ok=True); tot=np.zeros(8); lo,hi=P.min(0)-6,P.max(0)+6
ch=np.unique((P//128).astype(int),axis=0); ch=np.unique(np.concatenate([ch+np.array(d)-1 for d in np.ndindex(3,3,3)]),axis=0); ch=ch[((ch+1)*128>lo).all(1)&(ch*128<hi).all(1)]
for Vn in sorted(glob.glob(LAB+"/*-x[0-9]*[0-9].zarr")):
    M=json.load(open(Vn+"/.zarray")); sp=M.get("dimension_separator","."); C=numcodecs.get_codec(M["compressor"]); done=0
    for k in ch:
        f=Vn+"/"+sp.join(map(str,k)); 
        if not os.path.exists(f): continue
        a=np.frombuffer(C.decode(open(f,"rb").read()),"u1").reshape(128,128,128).copy(); q=np.argwhere((a>0)&(a!=2)); q=q[((q+k*128>lo)&(q+k*128<hi)).all(1)]
        if not len(q): continue
        d,i=T.query(q+k*128,distance_upper_bound=4); ok=np.isfinite(d); v=np.zeros(len(q),"u1"); v[ok]=V[i[ok]]; g=v>0; old=a[tuple(q[g].T)]; new=v[g]; tot+=[g.sum(),(new>127).sum(),((new>127)&(old<=14)).sum(),((new<=127)&(old>127)).sum(),((new>127)&(old>127)).sum(),((new<=127)&(old<=127)).sum(),0,0]
        if g.any(): new=np.where(new==2,1,new); a[tuple(q[g].T)]=new; t=OUT+"/"+os.path.basename(Vn); os.makedirs(t,exist_ok=True); open(t+"/"+sp.join(map(str,k)),"wb").write(C.encode(a.tobytes())); done+=1
    if done: json.dump(M,open(OUT+"/"+os.path.basename(Vn)+"/.zarray","w")); print(os.path.basename(Vn),done,"chunks written anew")
n,ink,c1,c2,b1,b0=tot[:6]; print("HANDOVER voxels %d, ink by hand %.3f; both say ink %.3f, both not %.3f of all; hand ink where the readers say none: %.3f of the hand's ink; hand blank where the readers say ink: %.3f of the hand's blank"%(n,ink/max(n,1),b1/max(n,1),b0/max(n,1),c1/max(ink,1),c2/max(n-ink,1)))
