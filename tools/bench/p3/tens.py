import numpy as np,glob,subprocess,os
H=96;N=H**3;L=[l.split() for l in open(sorted(glob.glob("t54/*.tsv"))[0]) if l[0].isdigit()]; pos={int(a[0]):tuple(map(int,a[4:7])) for a in L}
rng=np.random.default_rng(1); ids=rng.choice([i for i in pos if pos[i][0]==8470],400,replace=False); wr=lambda a:a-np.rint(a); z=8470+96; T={}
for k in["sp"]+[f"t{j}" for j in range(6)]:
    subprocess.run(["./uw","box",f"fit/{k}",str(z//2),"0","0","1","5301","5301","t.box"],check=True,stdout=subprocess.DEVNULL);T[k]=np.fromfile("t.box",np.uint8).reshape(5301,5301)
os.remove("t.box"); A=[];B=[];rho=[]
for i in ids:
    _,y,x=pos[i]; b=np.fromfile(f"t54/t{i:07d}.bin",np.uint8); p=b[:2*N].view(np.int16).reshape(H,H,H)/2048.; m=b[3*N:4*N].reshape(H,H,H)>0; P=p[48:50]; g=[wr(P[1]-P[0]),wr(np.roll(P[0],-1,0)-P[0]),wr(np.roll(P[0],-1,1)-P[0])]; s=slice(40,56); mm=m[48][s,s]&(T["sp"][y//2+40:y//2+56,x//2+40:x//2+56]>0)
    if mm.mean()<.9: continue
    M=np.array([[(u[s,s]*v[s,s])[mm].mean() for v in g] for u in g]); w,V=np.linalg.eigh(M); n=V[:,2]
    if (w[2]-w[1])/w.sum()<.9: continue
    A.append([n[0]**2,n[1]**2,n[2]**2,n[0]*n[1],n[0]*n[2],n[1]*n[2]]); B.append([T[f"t{j}"][y//2+40:y//2+56,x//2+40:x//2+56][mm].mean() for j in range(6)]); rho.append((np.sqrt(np.trace(M))/2,(4/T["sp"][y//2+40:y//2+56,x//2+40:x//2+56][mm]).mean()))
A,B,rho=map(np.array,(A,B,rho)); print(len(A),"tiles; rows t0..t5, columns zz yy xx zy zx yx"); print(np.corrcoef(A.T,B.T)[6:,:6].round(2)); print("rho: tiles, ufsm median",np.median(rho,0).round(4),"ratio p25/50/75",np.percentile(rho[:,0]/rho[:,1],[25,50,75]).round(3))
for j in range(6): k=np.abs(np.corrcoef(A.T,B[:,j])[6,:6]).argmax(); print(f"t{j} ~",["zz","yy","xx","zy","zx","yx"][k],np.polyfit(A[:,k],B[:,j],1).round(1))
