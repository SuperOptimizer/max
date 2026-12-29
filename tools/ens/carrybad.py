"""carrybad.py IN.npz STRIPDIR UM OUTSET CUTCOL FACE: a hand label spoilt on purpose, to see whether carry.py refuses it. The label as carried (IN.npz) is written anew as a volume in the scan's own place: right of strip column CUTCOL onto its own sheet, left of it one turn off, onto the strip's next turn behind, cell by cell where the normal meets it.
OUTSET.zarr and OUTSET.lst (windows with the scan as it is)"""
import sys,os,json,numpy as np,numcodecs; from scipy import ndimage as nd; from scipy.spatial import cKDTree
IN,B,UM,OUT,CUT,FACE=sys.argv[1:7]; UM,CUT,FACE=float(UM),int(CUT),float(FACE); X=np.load(B+"/geo/s.xyz.npy",mmap_mode="r"); G=np.load(B+"/geo/s.g.npy",mmap_mode="r"); H,L=G.shape
z=np.load(IN); h=z["hand"]; a0=int(z["col0"]); r,c=np.nonzero(h); val=h[r,c]; c=c+a0; r0,r1=max(r.min()//2-8,0),min(r.max()//2+9,H)
cs=np.unique(c//2//256); P=[];N=[];V=[];K=[]
def geo(ca,cb): x=np.asarray(X[r0:r1,ca:cb],"f4")*2-.5; F=np.isfinite(x).all(-1)&(np.asarray(G[r0:r1,ca:cb])>=2); w=nd.gaussian_filter(F.astype("f4"),1.5); S=np.stack([nd.gaussian_filter(np.where(F,x[...,i],0),1.5) for i in range(3)],-1)/np.maximum(w,1e-3)[...,None]; n=np.cross(np.gradient(S,axis=1),np.gradient(S,axis=0)); return np.where(F[...,None],x,S),n/np.maximum(np.linalg.norm(n,axis=-1,keepdims=True),1e-6),F
for q in cs:
    ca,cb=max(q*256-8,0),min(q*256+264,L); x,n,F=geo(ca,cb); up=lambda a: np.stack([nd.zoom(a[...,i],(2,2),order=1,grid_mode=True,mode="nearest") for i in range(3)],-1); x,n=up(x),up(n); m=c//2//256==q; i,j=r[m]-2*r0,c[m]-2*ca; P.append(x[i,j]); N.append(n[i,j]); V.append(val[m]); K.append(c[m]//2)
P,N,V,K=(np.concatenate(v) for v in (P,N,V,K)); N/=np.linalg.norm(N,axis=1,keepdims=True)
# the next turn behind: nodes of the strip within a few turns
lo,hi=P.min(0)-60,P.max(0)+60; near=[]
for q in range(max(cs.min()-9,0),cs.max()+10): 
    if q*256>=L: break
    x=np.asarray(X[r0:r1,q*256:min(q*256+256,L)],"f4")*2-.5; g=np.asarray(G[r0:r1,q*256:min(q*256+256,L)]); k=np.isfinite(x).all(-1)&(g>=2)&((x>lo)&(x<hi)).all(-1); i,j=np.nonzero(k); near.append(np.c_[x[k],i+r0,j+q*256])
near=np.concatenate(near); T=cKDTree(near[:,:3]); bad=K<CUT; to=np.full(len(P),np.nan); idx=np.flatnonzero(bad)
for t in np.arange(8,49,1.):
    if not len(idx): break
    d,i=T.query(P[idx]+t*N[idx],distance_upper_bound=6); ok=np.isfinite(d); ok[ok]&=np.abs(near[i[ok],4]-K[idx[ok]])>200; e=np.einsum("ij,ij->i",near[i[ok],:3]-P[idx[ok]],N[idx[ok]]); to[idx[ok]]=e; idx=idx[~ok]
print("cells",len(P),"to be laid one turn off",bad.sum(),"of these a next turn found",np.isfinite(to[bad]).sum(),"at voxels",np.nanpercentile(to[bad],[5,50,95]))
D=np.where(bad,to,0); k=np.isfinite(D); P,N,V,D=P[k],N[k],V[k],D[k]; pts=[];vs=[]
for t in (0,): pts.append(np.rint(P+(D+FACE+t)[:,None]*N).astype(int)); vs.append(V)
pts=np.concatenate(pts); vs=np.concatenate(vs); shp=[int(v) for v in np.ceil((X.shape[0]*8+4000,9000,9000))]; os.makedirs(OUT+".zarr",exist_ok=True); Z=numcodecs.Zstd(3); json.dump(dict(zarr_format=2,shape=[24320,9000,9000],chunks=[128]*3,dtype="|u1",compressor=dict(id="zstd",level=3),fill_value=0,order="C",filters=None),open(OUT+".zarr/.zarray","w"))
ch=pts//128; key=ch@np.array([1<<40,1<<20,1]); o=np.argsort(key,kind="stable"); st=np.r_[np.unique(key[o],return_index=True)[1],len(o)]
for a,b in zip(st[:-1],st[1:]): v=np.zeros((128,)*3,"u1"); q=pts[o[a:b]]%128; v[tuple(q.T)]=vs[o[a:b]]; dd,ii=nd.distance_transform_edt(v==0,return_indices=True); v=np.where(dd<=2.9,v[tuple(ii)],0).astype("u1"); open(OUT+".zarr/"+".".join(map(str,ch[o[a]])),"wb").write(Z.encode(v.tobytes()))
w=np.unique(pts//112,axis=0)*112-56; open(OUT+".lst","w").writelines("%d %d %d 224 x - %s x/%s.zarr 1 0 0 0 0 1 0 0 0 0 1 0\n"%(*q,UM,os.path.basename(OUT)) for q in w); print("BAD",len(st)-1,"chunks",len(w),"windows")
