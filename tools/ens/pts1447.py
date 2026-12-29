# pts1447.py: a judge on PHerc1447: 2 cm2 by lot in each of eight columns where a blind judge saw rows (core side): places of 64 x 64 nodes, dark patches out, read by the teachers; turnjudge.py's points. After the lot nothing is chosen
import os,sys,csv,numpy as np; sys.path.insert(0,os.environ["STRIPS"]); from win import Strip
B=os.environ["STRIPS"]+"/1447/"; W=os.environ["ARM"]+"/"; CM=8e-4*8.64; X=np.load(B+"geo/s.xyz.npy",mmap_mode="r"); g=np.load(B+"geo/s.g.npy",mmap_mode="r"); H,L=g.shape; D=np.unpackbits(np.load(B+"mask.npy"))[:H*L].reshape(H,L); S=Strip("1447"); r0=np.random.default_rng(1447)
C={int(t["column"]):t for t in csv.DictReader(open(B+"columns.tsv"),delimiter="\t")}; P=[];N=[];T=[];R=[];V=[]; a2=(CM/2)**2
for j,k in enumerate((6,11,15,23,25,30,37,1)):
    t=C[k]; a,b,u,v=(int(t[n]) for n in ("column_from","column_to","row_from","row_to")); x=np.asarray(X[u:v+2,a:b+2],"f8")*2-.5; G=(np.asarray(g[u:v+2,a:b+2])>=2)&np.isfinite(x).all(-1); dk=D[u:v+2,a:b+2]>0; n=np.cross(np.gradient(x,axis=1),np.gradient(x,axis=0)); n/=np.maximum(np.linalg.norm(n,axis=-1,keepdims=True),1e-6)
    q=G[:-1,:-1]&G[1:,:-1]&G[:-1,1:]&G[1:,1:]&np.isfinite(n[:-1,:-1]).all(-1)&~dk[:-1,:-1]; m=S.get(a,b+3,u,v+4,"core"); f=S.f
    pl=[(y,z) for y in range(0,q.shape[0]-63,64) for z in range(0,q.shape[1]-63,64)]; ok=[]
    for y,z in pl:
        e=m[int(y*f):int((y+64)*f),int(z*f):int((z+64)*f)]
        if q[y:y+64,z:z+64].mean()>.8 and np.isfinite(e).mean()>.9 and dk[y:y+64,z:z+64].mean()<.05: ok.append((y,z))
    ch=[ok[i] for i in r0.permutation(len(ok))[:11]]; s=0
    for y,z in ch:
        r,c=np.nonzero(q[y:y+64,z:z+64]); r+=y; c+=z
        for i in (.25,.75):
            for l in (.25,.75):
                F=lambda A: (A[r,c]*(1-i)+A[r+1,c]*i)*(1-l)+(A[r,c+1]*(1-i)+A[r+1,c+1]*i)*l; e=m[((r+i+.5)*f).astype(int),((c+l+.5)*f).astype(int)]; h=np.isfinite(e); P.append(F(x)[h]); N.append(n[r,c][h]); T.append(np.full(h.sum(),j)); R.append(np.stack([r+u+i,c+a+l],1)[h]); V.append(np.rint(1+254*e[h])); s+=h.sum()
    print("column",k,"%.1f to %.1f cm"%(a*CM,b*CM),"places",len(pl),"fit",len(ok),"drawn",len(ch),"%.2f cm2, dark %.2f"%(s*a2,dk.mean()))
P,N,T,R,V=(np.concatenate(v) for v in (P,N,T,R,V)); K=np.unique(np.concatenate([np.floor((P+d*N)/192).astype(int) for d in (-5,0,5)]),axis=0); np.savetxt(W+"p1447.lst",K,"%d"); np.savez_compressed(W+"p1447.npz",P=P.astype("f4"),n=N.astype("f4"),t=V.astype("u1"),turn=T.astype("u1"),rc=R.astype("f4")); print(len(P)*a2,"cm2, over .5 raw %.3f"%(V>128).mean(),len(K),"chunks; z to",P[:,0].max())
