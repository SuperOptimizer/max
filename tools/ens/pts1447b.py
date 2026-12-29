# pts1447b.py: the long run's judge on PHerc1447: the two held-out columns (11 and 39, by lot), core side, dark patches out, turnjudge.py's points. ALL: the whole columns (for the end). LOOK: a stretch 4 cm high over the whole width of each, its place by lot (seed 20261228) (for the looks)
import os,csv,numpy as np,sys; sys.path.insert(0,os.environ["STRIPS"]); from win import Strip
B=os.environ["STRIPS"]+"/1447/"; W=os.environ["ARM"]+"/"; CM=8e-4*8.64; X=np.load(B+"geo/s.xyz.npy",mmap_mode="r"); g=np.load(B+"geo/s.g.npy",mmap_mode="r"); H,L=g.shape; D=np.unpackbits(np.load(B+"mask.npy"))[:H*L].reshape(H,L); S=Strip("1447"); r0=np.random.default_rng(20261228)
C={int(t["column"]):t for t in csv.DictReader(open(B+"columns.tsv"),delimiter="\t")}; P=[];N=[];T=[];R=[];V=[];K=[]; a2=(CM/2)**2
for j,k in enumerate((11,39)):
    t=C[k]; a,b,u,v=(int(t[n]) for n in ("column_from","column_to","row_from","row_to")); hh=int(round(4/CM)); w0=u+int(r0.integers(0,max(v-u-hh,1))); x=np.asarray(X[u:v+2,a:b+2],"f8")*2-.5; G=(np.asarray(g[u:v+2,a:b+2])>=2)&np.isfinite(x).all(-1); dk=D[u:v+2,a:b+2]>0; n=np.cross(np.gradient(x,axis=1),np.gradient(x,axis=0)); n/=np.maximum(np.linalg.norm(n,axis=-1,keepdims=True),1e-6)
    q=G[:-1,:-1]&G[1:,:-1]&G[:-1,1:]&G[1:,1:]&np.isfinite(n[:-1,:-1]).all(-1)&~dk[:-1,:-1]; m=S.get(a,b+3,u,v+4,"core"); f=S.f; r,c=np.nonzero(q); s=0
    for i in (.25,.75):
        for l in (.25,.75):
            F=lambda A: (A[r,c]*(1-i)+A[r+1,c]*i)*(1-l)+(A[r,c+1]*(1-i)+A[r+1,c+1]*i)*l; e=m[np.minimum(((r+i+.5)*f).astype(int),m.shape[0]-1),np.minimum(((c+l+.5)*f).astype(int),m.shape[1]-1)]; h=np.isfinite(e); P.append(F(x)[h]); N.append(n[r,c][h]); T.append(np.full(h.sum(),j)); R.append(np.stack([r+u+i,c+a+l],1)[h]); V.append(np.rint(1+254*e[h])); K.append((r[h]+u>=w0)&(r[h]+u<w0+hh)); s+=h.sum()
    print("column",k,"rows",u,v,"whole %.1f cm2"%(s*a2),"look rows",w0,w0+hh,"dark %.2f"%dk.mean(),flush=True)
P,N,T,R,V,K=(np.concatenate(q) for q in (P,N,T,R,V,K))
for nm,k in (("p1447all",np.ones(len(P),bool)),("p1447look",K)):
    p,n=P[k],N[k]; c=np.unique(np.concatenate([np.floor((p+d*n)/192).astype(int) for d in (-5,0,5)]),axis=0); np.savetxt(W+nm+".lst",c,"%d"); np.savez_compressed(W+nm+".npz",P=p.astype("f4"),n=n.astype("f4"),t=V[k].astype("u1"),turn=T[k].astype("u1"),rc=R[k].astype("f4")); print(nm,"%.1f cm2, over .5 raw %.3f"%(len(p)*a2,(V[k]>128).mean()),len(c),"chunks; z",p[:,0].min(),p[:,0].max())
