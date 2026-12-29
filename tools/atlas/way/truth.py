"""The canonical net at 2.4 um and V3, V4, Studio at 9.6 um on our strip of PHerc1667, against the organisers' hand labels that lie on it (voxels within 3 under to 2 over the surface). Every 4th pixel of the maps (37 um). AUC, errors over places of 3 mm; also by the team's winding."""
import os,sys,glob,json; os.chdir(os.path.expanduser("~/inkgen/atlas")); sys.path[:0]=["strips"]; import numpy as np,pyarrow.parquet as pq,numcodecs; from win import *
LAB=sys.argv[1:] or [os.path.expanduser(p) for p in ("~/labels/set/pherc1667-org.zarr","~/labels/set2/pherc1667-w029.zarr")]; S=Strip("1667"); f=S.f; H,W=map(int,open("new/1667/s.txt").read().split()[:2]); X=np.memmap("new/1667/s.xyz.f4","<f4","r",shape=(H,W,3)); G=np.memmap("new/1667/s.g.u8","u1","r",shape=(H,W))
def vol(d,p):
    J=json.load(open(d+"/.zarray")); n=128; C=numcodecs.get_codec(J["compressor"]); k=np.rint(p).astype(np.int64); c=k//n; key=c@np.array([1<<40,1<<20,1]); o=np.argsort(key,kind="stable"); st=np.r_[np.unique(key[o],return_index=True)[1],len(o)]; out=np.zeros(len(p),np.uint8)
    for a,b in zip(st[:-1],st[1:]):
        I=o[a:b]; e=c[I[0]]; w=d+"/"+".".join(map(str,e))
        if os.path.exists(w): out[I]=np.frombuffer(C.decode(open(w,"rb").read()),np.uint8).reshape(n,n,n)[tuple((k[I]-e*n).T)]
    return out
R=[]
for q in sorted(glob.glob("strips/1667cn/m9/*.parquet")):
    for t in pq.ParquetFile(q).iter_batches(8,columns=["top","left","height","width","cn_core"]):
        for i in range(t.num_rows):
            T,L,h,w=(t.column(k)[i].as_py() for k in ("top","left","height","width")); c=np.frombuffer(t.column("cn_core")[i].as_buffer(),"u1").reshape(h,w)[2::4,2::4]; y,x=(T+np.arange(2,h,4)+.5)/f-.5,(L+np.arange(2,w,4)+.5)/f-.5; I,J=np.meshgrid(y,x,indexing="ij"); a,b=I.astype(int),J.astype(int); ok=(c>0)&(a>=0)&(b>=0)&(a+1<H)&(b+1<W); a,b=np.clip(a,0,H-2),np.clip(b,0,W-2); a0,b0=a.min(),b.min(); Y=np.array(X[a0:a.max()+2,b0:b.max()+2],"f8")*2-.5; g=np.array(G[a0:a.max()+2,b0:b.max()+2]); a-=a0;b-=b0; u,v=(I-a-a0)[...,None],(J-b-b0)[...,None]; P=(Y[a,b]*(1-u)+Y[a+1,b]*u)*(1-v)+(Y[a,b+1]*(1-u)+Y[a+1,b+1]*u)*v; N=np.cross(Y[a,b+1]-Y[a,b],Y[a+1,b]-Y[a,b]); N/=np.maximum(np.linalg.norm(N,axis=-1,keepdims=True),1e-6); ok&=np.isfinite(P).all(-1)&np.isfinite(N).all(-1)&(g[a,b]>=2)
            if not ok.any(): continue
            Q=np.stack([np.maximum.reduce([vol(d,(P+k*N)[ok]) for d in LAB]) for k in range(-3,3)]); ink=(Q>127).any(0); lab=(Q>0).any(0)
            if not lab.any(): continue
            m=[S.px(L,L+w,T,T+h,"core",(n,))[2::4,2::4][ok][lab] for n in ("v3","v4","st")]; R.append(np.stack([I[ok][lab],J[ok][lab],ink[lab],(c[ok][lab]-1.)/254,*m],1).astype("f4"))
R=np.concatenate(R); R=R[np.isfinite(R).all(1)]; np.save("strips/1667cn/truth.npy",R); print("cells of 37 um with a hand label and all four maps:",len(R),"= %.2f cm2, ink %.3f"%(len(R)*(4*9.362e-4)**2,R[:,2].mean()))
