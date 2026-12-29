# PHerc1447's nine test places (places21.tsv, use TEST; two dozen cm apart, never taught by lists that keep 5 mm off them) as one judge, made like pann.npz (ptsann.py): turn 0..8 the place. OUT nine.npz, nine.lst (chunks of 192)
import os,sys,csv,numpy as np; ST=os.environ["STRIPS"]; sys.path.insert(0,ST); os.chdir(ST); from win import Strip
B=ST+"/1447/"; W=os.environ["ARM"]+"/"; CM=8e-4*8.64; X=np.load(B+"geo/s.xyz.npy",mmap_mode="r"); g=np.load(B+"geo/s.g.npy",mmap_mode="r"); H,L=g.shape; D=np.unpackbits(np.load(B+"mask.npy"))[:H*L].reshape(H,L); S=Strip("1447"); f=S.f; A=[[],[],[],[],[]]
for j,p in enumerate([r for r in csv.DictReader(open(B+"others/places21.tsv"),delimiter="\t") if r["use"]=="TEST"]):
    u,v=int(p["row_from"]),int(p["row_to"]); a,b=sorted(int(round(float(p[k])/CM)) for k in ("left_cm","right_cm")); x=np.asarray(X[u:v+2,a:b+2],"f8")*2-.5; G=(np.asarray(g[u:v+2,a:b+2])>=2)&np.isfinite(x).all(-1); dk=D[u:v+2,a:b+2]>0
    n=np.cross(np.gradient(x,axis=1),np.gradient(x,axis=0)); n/=np.maximum(np.linalg.norm(n,axis=-1,keepdims=True),1e-6); q=G[:-1,:-1]&G[1:,:-1]&G[:-1,1:]&G[1:,1:]&np.isfinite(n[:-1,:-1]).all(-1)&~dk[:-1,:-1]; m=S.get(a,b+3,u,v+4,"core"); r,c=np.nonzero(q); c0=len(A[0]); t=0; big=0
    for i in (.25,.75):
        for l in (.25,.75):
            F=lambda Z: (Z[r,c]*(1-i)+Z[r+1,c]*i)*(1-l)+(Z[r,c+1]*(1-i)+Z[r+1,c+1]*i)*l; e=m[np.minimum(((r+i+.5)*f).astype(int),m.shape[0]-1),np.minimum(((c+l+.5)*f).astype(int),m.shape[1]-1)]; h=np.isfinite(e)
            for k,o in zip(A,(F(x)[h],n[r,c][h],np.stack([r+u+i,c+a+l],1)[h],np.rint(1+254*e[h]),np.full(h.sum(),j,"u1"))): k.append(o)
            t+=h.sum(); big+=(e[h]>.6).sum()
    print(p["place"],p["by_eye"],"%.2f cm2, readers over .6: %.3f"%(t*(CM/2)**2,big/max(t,1)),"z %.0f-%.0f"%(np.nanmin(x[...,0]),np.nanmax(x[...,0])),"table z",p["z"])
P,N,R,V,T=(np.concatenate(k) for k in A); c=np.unique(np.concatenate([np.floor((P+d*N)/192).astype(int) for d in (-5,0,5)]),axis=0); np.savetxt(W+"nine.lst",c,"%d",newline="\n"); np.savez_compressed(W+"nine.npz",P=P.astype("f4"),n=N.astype("f4"),t=V.astype("u1"),turn=T,rc=R.astype("f4")); print(len(P),"points",len(c),"chunks; z",P[:,0].min(),P[:,0].max())
