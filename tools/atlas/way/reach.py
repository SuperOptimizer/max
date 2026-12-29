"""reach.py: on a machine: how far known label blocks (8 voxels a side, NPZ of block numbers) lie on a strip, centimetre by centimetre from the core. MAP.xyz.npy, MAP.g.npy, NPZ, UM"""
import sys,numpy as np
X=np.load(sys.argv[1]+".xyz.npy",mmap_mode="r"); G=np.load(sys.argv[1]+".g.npy",mmap_mode="r"); L=np.load(sys.argv[2]); um=float(sys.argv[3]); h,w=G.shape; cm=8*um*1e-4; S=(2425,963,963); V={}
for n in L.files: v=np.zeros(S,bool); v[tuple(L[n].T.astype(int))]=1; V[n]=v
e=[int(c/cm) for c in range(0,int(w*cm)+2,1)]; R={n:[] for n in V}; T=[]
for a,b in zip(e,e[1:]):
    b=min(b,w); x=np.array(X[::2,a:b:2]); g=np.array(G[::2,a:b:2])>=2; k=np.isfinite(x[...,0])&g; p=np.floor((x[k]*2-.5)/8+.0625).astype(int).clip(0,np.array(S)-1); T.append(int(k.sum())); [R[n].append(int(V[n][tuple(p.T)].sum())) for n in V]
T=np.array(T); A=(2*cm)**2; print("read ground cm2 %.0f"%(T.sum()*A))
for n in V:
    r=np.array(R[n]); z=np.flatnonzero(r*A>.05); print(n,"on the strip %.1f cm2; centimetres with more than .05 cm2: first %s last %s; 0-16 cm %.2f, 16-32 %.2f, 32-60 %.2f, 60-95 %.2f, 95-120 %.2f, 120-195 %.2f, 195-222 %.2f, beyond %.2f cm2"%(r.sum()*A,z[0] if len(z) else None,z[-1] if len(z) else None,*(r[a:b].sum()*A for a,b in ((0,16),(16,32),(32,60),(60,95),(95,120),(120,195),(195,222),(222,2000))))); print("   cm2 a cm, 0..40:"," ".join("%.2f"%(v*A) for v in r[:40]))
