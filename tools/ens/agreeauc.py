"""agreeauc.py FIRST.npz NAME=FILE.npz ..: ptspic.py's pictures of held-out stretches: how well each save tells the readers' ink from blank on ground where, by their mean, all three agree (.56 or more, under .30; agree.py), and on the ground between (.30 to .56, cut at .43), beside the same on all of it (cut at .52, blank to .30 as turnjudge.py). Errors by places of 4.8 mm (139 pixels), paired with FIRST. FACE=1: read on the written side of the sheet alone (ptspic.py's NAMEF_j)"""
import os,sys,numpy as np
FACE="FACE" in os.environ
from scipy.stats import rankdata
def auc(v,y): n=y.sum(); m=len(y)-n; return (rankdata(v)[y].sum()-n*(n+1)/2)/(n*m) if n and m else np.nan
F=[("start",sys.argv[1])]+[x.split("=",1) for x in sys.argv[2:]]; Z=[(n,np.load(f)) for n,f in F]; T=[];V=[[] for _ in Z];W=[]; w0=0
for j in range(9):
    if f"tea_{j}" not in Z[0][1]: break
    t=Z[0][1][f"tea_{j}"]; ok=t>0; A=[z[max((k for k in z.files if k.endswith(f"_{j}") and k[:4] not in ("tea_","rows") and k.endswith(f"F_{j}")==FACE),key=lambda k: k[:6]=="start_")] for _,z in Z]; [None for a in A if a.shape!=t.shape and sys.exit("other shapes")]; s=np.zeros_like(ok); s[::2,::2]=True; ok&=s; T.append((t[ok].astype("f4")-1)/254); [v.append(a[ok].astype("f4")) for v,a in zip(V,A)]; y,x=np.nonzero(ok); W.append(w0+y//139*1000+x//139); w0+=10**6
T=np.concatenate(T); W=np.unique(np.concatenate(W),return_inverse=True)[1]; V=[np.concatenate(v) for v in V]
for nm,k,y in (("where they agree",(T>=.56)|(T<.30),T>=.56),("between",(T>=.30)&(T<.56),T>=.43),("all",(T>=.52)|(T<.30),T>=.52)):
    K=np.flatnonzero(k); r=np.random.default_rng(1); G=[K[W[K]==w] for w in np.unique(W[K])]; full=[auc(v[K],y[K]) for v in V]; B=[]
    for _ in range(40): I=np.concatenate([G[i] for i in r.integers(0,len(G),len(G))]); I=I[::max(1,len(I)//60000)]; B.append([auc(v[I],y[I]) for v in V])
    B=np.array(B); print(f"{nm:17s} {len(K)/len(T):.2f} of the ground, ink {y[K].mean():.3f}: "+", ".join(f"{n} {f:.3f}"+(f" ({f-full[0]:+.3f}+-{(B[:,i]-B[:,0]).std():.3f})" if i else "") for i,((n,_),f) in enumerate(zip(Z,full))))
