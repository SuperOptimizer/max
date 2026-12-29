"""trustpts.py OUT BOXES.. [--sure FILE H W]: where the labelled ground of a strip is trusted: a point every E nodes of 8 voxels (--step, 4: .0897 mm2 each) of the ground whose answers count, z y x in voxels of the scan the strip was read from, class 2 likely, 3 trusted, 4 likely but as clean as trusted (its maker's judgement): from class 3 on, count it as trusted. OUT.npz (zyx int16, cls u8, box u16, boxes) and OUT.csv (a line a box, cm2)"""
import sys,json,numpy as np
A=sys.argv[1:]; S=None
if "--sure" in A: i=A.index("--sure"); H,W=int(A[i+2]),int(A[i+3]); S=np.memmap(A[i+1],"u1","r",shape=(H,W)); del A[i:i+4]
E=4
if "--step" in A: i=A.index("--step"); E=int(A[i+1]); del A[i:i+2]
o,F=A[0],sorted(A[1:]); N,ST=92,80; P,C,B,names,rows=[],[],[],[],[]
for f in F:
    z=np.load(f,allow_pickle=False); I=z["rows"]; J=json.loads(z["strip"].tobytes()); L=json.loads(z["plan"].tobytes()); n=len(I); q=np.cumsum(np.ascontiguousarray(z["x"].T).reshape(-1).view("<i4").reshape(n,N,N,3),axis=2,dtype="i4"); G,T=z["g"],z["t"]; h,w,um=J["h"],J["w"],J["um"]; hold=J["hold"]; a=(N-ST)//2; s0=[0,0,0]; k0=len(names); names.append(L[0]["box"] if "box" in L[0] else f)
    for j in range(n):
        r,c=divmod(int(I[j]),1000000); r0,r1=(0 if r==0 else a),(N if r==h-N else a+ST); c0,c1=(0 if c==0 else a),(N if c==w-N else a+ST)
        y=np.arange(r0,r1); y=y[(r+y)%E==E//2]; x=np.arange(c0,c1); x=x[(c+x)%E==E//2]; x=x[[not any(p<=c+v<=e for p,e in hold) for v in x]] if hold else x
        if not len(x) or not len(y): continue
        m=np.ix_(y,x); g=G[j][m].copy(); X=q[j][m]; ok=(g>=2)&(T[j][m]==0)&(X[...,0]!=-(1<<30)); 
        if S is not None: u=np.array(S[r:r+N,c:c+N])[m]; g[(g==2)&(u>0)]=4
        v=np.rint(X[ok]/256.*2-.5).astype("i4"); assert v.min(initial=0)>=0 and v.max(initial=0)<32768; P.append(v.astype("i2")); C.append(g[ok]); B.append(np.full(int(ok.sum()),k0,"u2"))
        for i,t in enumerate((2,3,4)): s0[i]+=int((g[ok]==t).sum())
    cm=(8*E*um*1e-4)**2; rows.append((names[-1],*[v*cm for v in s0]))
P,C,B=map(np.concatenate,(P,C,B)); np.savez_compressed(o+".npz",zyx=P,cls=C,box=B,boxes=np.array(names)); 
with open(o+".csv","w") as f: f.write("box,labelled_cm2,trusted_cm2,share\n"); [f.write("%s,%.1f,%.1f,%.2f\n"%(b,l+t+s,t+s,(t+s)/max(l+t+s,1e-9))) for b,l,t,s in rows]
t=np.sum([r[1:] for r in rows],0); print(len(F),"boxes",len(P),"points; cm2 likely %.0f, trusted %.0f, sure %.0f"%tuple(t))
