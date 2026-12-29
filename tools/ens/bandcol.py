"""bandcol.py NAME ..: bands.py's table on PHerc0211's held-out columns 4 and 8 outside the dark patches: each map (col-NAME.npz of colpic.py, in ARM) against the readers' mean there (coltea.npz), by the size of the marks: differences of Gaussians. Read where all named maps have an answer (a look reads a stretch 4 cm high)"""
import os,sys,numpy as np; from scipy import ndimage as nd
W=os.environ.get("ARM",".")+"/"; PX=37.45e-3; S=[.05,.1,.2,.4,.8,1.6]; T=np.load(W+"coltea.npz"); f=lambda v: np.where(v>0,(v.astype("f4")-1)/254,np.nan)
def g(v,s): e=np.isfinite(v); w=nd.gaussian_filter(e.astype("f4"),s); return np.where(e,nd.gaussian_filter(np.where(e,v,0),s)/np.maximum(w,1e-3),np.nan)
M={n:{c:f(np.load(W+f"col-{n}.npz")[f"{n}_{c}"]) for c in (4,8)} for n in sys.argv[1:]}; X={c:f(T[f"tea_{c}"]) for c in (4,8)}; E={c:np.isfinite(X[c])&~(T[f"dark_{c}"]>0)&np.all([np.isfinite(m[c]) for m in M.values()],0) for c in (4,8)}
print("columns 4 and 8, %.1f cm2"%(sum(e.sum() for e in E.values())*(PX/10)**2)); print("map          all    "+"  ".join(f"{a}-{b}" for a,b in zip(S,S[1:]))+"   (mm)")
B=lambda v: [np.where(E[c],v[c],np.nan) for c in (4,8)]; cut=lambda P: np.concatenate([p[E[c]] for p,c in zip(P,(4,8))]); G0=[[g(x,s/PX) for s in S] for x in B(X)]; r=lambda a,b: float(np.corrcoef(a,b)[0,1])
for n,m in M.items():
    Y=B(m); G=[[g(y,s/PX) for s in S] for y in Y]; print(f"{n:12s} {r(cut(B(X)),cut(Y)):.3f}  "+"  ".join("%7.3f"%r(cut([a[k]-a[k+1] for a in G0]),cut([a[k]-a[k+1] for a in G])) for k in range(len(S)-1)),flush=True)
