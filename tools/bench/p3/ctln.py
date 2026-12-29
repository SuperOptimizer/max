"""ctln.py: the control for wallvote.py, run by ctl.sh: the numbers of slabs 0 - 2 with 36 blocks moved by a turn (docs/wsm.md, "The fibres judge the count")"""
import sys, numpy as np
Z=np.load("lay/gl.npz"); n=np.fromfile("J3/c.n","i4"); la=Z["at"]; nd=Z["node"]; T=Z["T"].astype("f8"); z=Z["x"][:,0]; print({k:Z[k].shape for k in Z.files}, la, n.shape, float(z.min()), float(z.max()))
assert la[-1]==len(n) or len(la)==3
rng=np.random.default_rng(1227); f=T-np.floor(T); H=float(z.max()-z.min()); z0=float(z.min()); own=n.copy(); L=[]
for b in range(6):
    for s in range(3):
        for v in range(2):
            t0=100+15*b; a0=(s+rng.uniform(.0,.5))/3; h0=z0+H*(.04+.48*v)+rng.uniform(0,.08)*H; d=int(rng.choice([-1,1])); base=np.floor(T-a0); k=(T-a0-base<1/6)&(base>=t0)&(base<t0+10)&(z>=h0)&(z<h0+.33*H); own[nd[k]]+=d; L.append((t0,s,v,d,int(k.sum()))); print(*L[-1],round(k.sum()/1700,1),"cm2")
own.tofile("ctl/w.n"); print("moved",np.mean(own!=n))
