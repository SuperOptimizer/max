"""winlevel.py DIR T [UM (9.6)] [TOP (12)]: do neighbouring windows of the 2.4 um net agree about the same papyrus? DIR: infer --raw's (windows of 256^3 cells of 9.6 um, their whole answers); T: infer's --t, in scan voxels of UM.
For every two windows that overlap along an axis, over the overlap's cells that hold scan, at least 8 cells from either face: the median difference of their logits (their level), and each one's share over .5.
A window's stand-off: the mean of its differences to its neighbours (over 1 logit: it stands off). Then what goes with it: the greys' mean and deviation, the share without scan, the share of air."""
import sys,os,numpy as np
D,T=sys.argv[1],int(sys.argv[2]); um=float(sys.argv[3]) if len(sys.argv)>3 else 9.6; top=int(sys.argv[4]) if len(sys.argv)>4 else 12; P=256; m=8
W={tuple(int(v) for v in l.split("\t")[:3]):np.array(l.split("\t")[3:],float) for l in open(D+"/windows.tsv")}; R=lambda k: np.memmap(D+"/%d.%d.%d.u8"%k,np.uint8,"r",shape=(P,)*3)
L=[]; N={k:[] for k in W}
for k in sorted(W):
    for a in range(3):
        n=tuple(k[i]+(i==a) for i in range(3))
        if n not in W: continue
        d=(W[n][:3]-W[k][:3])*um/9.6; s=np.rint(d).astype(int); lo=np.maximum(s,0)+m; hi=np.minimum(s,0)+P-m
        if (hi-lo<16).any(): continue
        A=R(k)[tuple(slice(i,j) for i,j in zip(lo,hi))]; B=R(n)[tuple(slice(i-q,j-q) for i,j,q in zip(lo,hi,s))]; w=(A>0)&(B>0)
        if w.sum()<20000: continue
        x,y=A[w].astype(int),B[w].astype(int); e=np.median(y-x)/16; L.append((k,n,e,100*(x>128).mean(),100*(y>128).mean(),100*((x>128)!=(y>128)).mean(),np.corrcoef(x,y)[0,1])); N[n].append(e); N[k].append(-e)
if not L: raise SystemExit("no two windows overlap")
E=np.array([l[2:] for l in L]); print(f"{len(W)} windows, {len(L)} pairs. Difference of level, logits: median {np.median(abs(E[:,0])):.2f}, nine in ten under {np.quantile(abs(E[:,0]),.9):.2f}, largest {abs(E[:,0]).max():.2f}; cells the two call differently: {E[:,3].mean():.2f} % on the average, {np.quantile(E[:,3],.9):.2f} at nine in ten, {E[:,3].max():.1f} at the most; r {np.median(E[:,4]):.3f}")
K=[k for k in W if N[k]]; o=np.array([np.mean(N[k]) for k in K]); X=np.array([W[k][3:] for k in K]); print(f"windows that stand off by over 1 logit: {(abs(o)>1).sum()} of {len(K)} ({100*(abs(o)>1).mean():.1f} %); by over 2: {(abs(o)>2).sum()}")
r=lambda a: np.argsort(np.argsort(a)); print("order of the stand-off against the window's   "+"   ".join(f"{n} {np.corrcoef(r(o),r(X[:,i]))[0,1]:+.2f}" for i,n in enumerate(("mean grey","deviation","no scan","air")) if X[:,i].std()>0))
print("window (chunk)      stand-off   mean  dev  no scan  air")
for i in np.argsort(-abs(o))[:top]: print("%-18s %+9.2f  %5.1f %5.1f  %6.3f %6.3f"%("%d %d %d"%K[i],o[i],*X[i]))
print("pairs that differ most: ink over .5 in the overlap, % of the cells that hold scan")
for l in sorted(L,key=lambda l:-l[5])[:top]: print("%d %d %d"%l[0],"|","%d %d %d"%l[1],"level %+.2f, ink %.1f and %.1f, called differently %.1f, r %.2f"%l[2:])
