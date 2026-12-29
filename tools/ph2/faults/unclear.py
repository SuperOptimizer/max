"""bt.py NAME..: false ink beside the sheet and on it, on the windows of two coarse scans (points where all three teachers are sure), by whether our labels know the ground: nets NAME (raw answers in /root/bt/NAME/SCAN), the first is the yardstick.
Every net is read at the cut where it finds as much of the teachers' sure ink (the most over layers -1 .. 3) as the first does at .5. Errors: windows drawn anew, paired"""
import sys,os,numpy as np
from numcodecs import Zstd
Z=Zstd(); US={"PHerc1756p.20261205132653":8.139,"P139r.20261223220525":9.362}; N=sys.argv[1:]; R={n:[] for n in N}; LAB=os.environ.get("LAB","/root/lab/big")
def lab(f,p):
    v=np.zeros(len(p),np.uint8); c=p//128; k=(c[:,0]<<40)|(c[:,1]<<20)|c[:,2]
    for q in np.unique(k):
        w=k==q; h=f"{f}/{int(q>>40)}.{int((q>>20)&0xfffff)}.{int(q&0xfffff)}"
        if os.path.exists(h): r=p[w]%128; v[w]=np.frombuffer(Z.decode(open(h,"rb").read()),np.uint8).reshape(128,128,128)[r[:,0],r[:,1],r[:,2]]
    return v
G=[]; g0=0
for s,us in US.items():
    d=np.load(f"/root/ph2/dp-{s}.npz"); t=d["t"]; w=d["w"]; tb=(t[0]<.28)&(t[1]<.28)&(t[2]<.21); ti=(t[0]>.7)&(t[1]>.57)&(t[2]>.85); k=tb|ti; pos,nn,w=d["pos"][k],d["n"][k],w[k]; tb,ti=tb[k],ti[k]
    A=np.loadtxt(f"/root/bt/{s}.at",ndmin=2); Q=pos[None]+nn[None]*(np.arange(-7,8)[:,None,None]*9.6/us); L=np.stack([lab(f"{LAB}/ens-{s}.zarr",np.rint(q).astype(np.int64)) for q in Q]); G.append((w+g0,tb,ti,L)); g0+=len(A)
    for n in N:
        X=[l.split() for l in open(f"/root/bt/{n}/{s}/windows.tsv")]; C=np.array([x[3:6] for x in X],float); V=np.zeros(L.shape,np.float32)
        for i in range(len(A)):
            j=int(np.abs(C-A[i]).max(1).argmin()); assert np.abs(C[j]-A[i]).max()<2,(s,i); m=w==i
            if not m.any(): continue
            v=np.fromfile(f"/root/bt/{n}/{s}/{X[j][0]}.{X[j][1]}.{X[j][2]}.u8",np.uint8).reshape(256,256,256); q=np.clip(np.rint((Q[:,m]-C[j])*us/9.6).astype(int),0,255); a=v[q[...,0],q[...,1],q[...,2]].astype(np.float32); V[:,m]=np.where(a>0,1/(1+np.exp(-(a-128)/16)),0)
        R[n].append(np.concatenate([V[:1],(V[:-2]+V[1:-1]+V[2:])/3,V[-1:]]))
w=np.concatenate([g[0] for g in G]); tb=np.concatenate([g[1] for g in G]); ti=np.concatenate([g[2] for g in G]); L=np.concatenate([g[3] for g in G],1); R={n:np.concatenate(v,1) for n,v in R.items()}; nw=w.max()+1; un=L==0
rng=np.random.default_rng(1); D=[np.bincount(rng.integers(0,nw,nw),minlength=nw) for _ in range(1000)]; near=slice(6,11); off=[0,1,2,3,11,12,13,14]
goal=(R[N[0]][near].max(0)[ti]>=.5).mean(); print(f"{nw} windows; sure blank {tb.sum()} points, sure ink {ti.sum()}; unknown to the labels {un[7][tb].mean():.2f} on the sheet, {un[off][:,tb].mean():.2f} beside it; ink found by the first at .5: {goal:.3f}")
def per(n):
    M=R[n]; b=np.sort(M[near].max(0)[ti])[::-1]; cut=b[min(int(round(goal*len(b))),len(b)-1)]; O={}
    for k,(ls,u) in {"on, known":([5,6,7,8,9],0),"on, unknown":([5,6,7,8,9],1),"beside, known":(off,0),"beside, unknown":(off,1)}.items():
        m=tb[None]&(un[ls]==bool(u)); h=(M[ls]>=cut)&m; ww=np.broadcast_to(w,m.shape); O[k]=(np.bincount(ww[m],minlength=nw).astype(float),np.bincount(ww[h],minlength=nw).astype(float))
    O["any layer -7..7"]=(np.bincount(w[tb],minlength=nw).astype(float),np.bincount(w[tb&(M.max(0)>=cut)],minlength=nw).astype(float)); return cut,O,(M[near].max(0)[ti]>=.5).mean(),(M.max(0)[tb]>=.5).mean()
B=None
for n in N:
    cut,O,f5,a5=per(n); print(f"{n}: at .5 ink found {f5:.3f}, blank called ink in any layer {a5:.4f}; cut for the first's share of ink {cut:.2f}"); B=B or O
    for k,(a,h) in O.items(): r=h.sum()/a.sum(); r0=B[k][1].sum()/B[k][0].sum(); e=np.std([(x*h).sum()/(x*a).sum()-(x*B[k][1]).sum()/(x*B[k][0]).sum() for x in D]); print(f"   {k:16s} blank called ink {r:.4f}   less the first {r-r0:+.4f} +- {e:.4f}")
