"""wide.py OUT [C0 C1 cm] [DRAWS]: upright bands where the sheet is thick from top to bottom (docs/fibre.md, 14)"""
import sys, json, glob, os, numpy as np, warnings; warnings.simplefilter("ignore")
from concurrent.futures import ProcessPoolExecutor
MM=26; CM=26/2*.00749; BANDS=[(0,730),(730,1390),(1390,2050),(2050,2768)]; WD=(6,8,10,13,16,20,25,30)
def grid():
    F=sorted(int(os.path.basename(f)[:-4]) for f in glob.glob("thick/[0-9]*.npz")); R=None
    for f in F:
        z=np.load(f"thick/{f}.npz")
        if R is None: R=z["rows"]; n=266078//MM; X=np.full((len(R),n*MM),np.nan,"f4")
        T=z["T"].astype("f4"); T=np.where((T>0)&(z["A"]>50),T,np.nan); a=2*f; b=min(a+T.shape[1],n*MM); X[:,a:b]=T[:,:b-a]
    X=X.reshape(len(R),n,MM); k=np.isfinite(X).sum(2)>=MM//2; t=np.full(k.shape,np.nan,"f4"); t[k]=np.log(np.nanmedian(X[k],1)); return R,t
def level(t):
    from numpy.lib.stride_tricks import sliding_window_view as sw
    p=np.pad(t,((0,0),(60,60)),constant_values=np.nan); return np.stack([r-np.nanmedian(sw(q,121)[:,::3],1) for r,q in zip(t,p)])
def three(R,u): m=len(R)//3; return R[:3*m].reshape(m,3).mean(1),np.nanmean(u[:3*m].reshape(m,3,-1),1)
def cs(u): k=np.isfinite(u); return np.pad(np.cumsum(np.where(k,u,0),1),((0,0),(1,0))),np.pad(np.cumsum(k,1),((0,0),(1,0)))
def contrast(u):
    S,K=cs(u); n=u.shape[1]; O=[]
    def m(a,b):   # mean of u[c+a:c+b]
        c=np.arange(n); i,j=np.clip(c+a,0,n),np.clip(c+b,0,n); k=K[:,j]-K[:,i]; return np.where(k>=.5*(b-a),(S[:,j]-S[:,i])/np.maximum(k,1),np.nan)
    for w in WD: v=m(0,w)-.5*(m(-10,0)+m(w,w+10)); O.append(v/np.nanstd(v))
    return np.stack(O).astype("f4")
def run(Z,rows):
    c=np.zeros(Z.shape[1],"f4"); S=[]; n=len(c)
    for i in rows: p=np.pad(c,1,constant_values=-1e9); q=np.stack([p[1:-1],p[:-2]-.1,p[2:]-.1]); s=q.argmax(0); S.append(s); c=q[s,np.arange(n)]+Z[i]
    return c,S
def trace(A,B,j,h):
    P=np.zeros(h,int); mid=h//2; n=len(A[0]); c=j
    for i in range(mid-1,-1,-1): c=min(max(c,0),n-1); P[i]=c; c+=(0,-1,1)[A[i][c]]
    c=j
    for k in range(h-mid-1,-1,-1): i=h-1-k; c=min(max(c,0),n-1); P[i]=c; c+=(0,-1,1)[B[k][c]]
    return P
def places(V,top=120,least=.35):
    C=[]; h,n=V.shape[1:]; mid=h//2
    for iw,w in enumerate(WD):
        v=V[iw]; k=np.isfinite(v); z=np.where(k,np.clip(v,-3,4),0); a,A=run(z,range(mid)); b,B=run(z,range(h-1,mid-1,-1)); p=np.pad(b,1,constant_values=-1e9); t=(a+p[1:-1])/h
        for j in np.argsort(-t)[:400]:
            if t[j]<least: break
            P=trace(A,B,j,h); q=k[np.arange(h),P]
            if q.mean()<.5: continue
            C.append((float(z[np.arange(h),P][q].mean()),w,P))
    C.sort(key=lambda c:-c[0]); O=[]
    for s,w,P in C:
        if all(((P+w<=q)|(P>=q+x)).mean()>.8 for _,x,q in O): O.append((s,w,P))
        if len(O)>=top: break
    return O
def init(u,r): global UU,RW; UU,RW=u,r
def draw(seed):
    g=np.random.default_rng(seed); Y=UU.copy()
    for b,(lo,hi) in enumerate(BANDS): k=(RW>=lo)&(RW<hi); Y[k]=np.roll(UU[k],int(g.integers(30,301)*g.choice([-1,1])),1)
    return [s for s,_,_ in places(contrast(Y))]
if __name__=="__main__":
    R,t=grid(); R,u=three(R,level(t)); lo,hi=(int(float(v)/CM) for v in sys.argv[2:4]) if len(sys.argv)>3 else (0,u.shape[1]); u=u[:,lo:hi]; O=places(contrast(u)); s=np.array([o[0] for o in O]); print("steps of height",len(R),"known",np.isfinite(u).mean().round(2),"places",len(O),s[:20].round(2),flush=True)
    with ProcessPoolExecutor(8,initializer=init,initargs=(u,R)) as e: N=list(e.map(draw,range(int(sys.argv[4]) if len(sys.argv)>4 else 200)))
    al=np.sort(np.concatenate([np.array(x) for x in N]))[::-1]; fr=[np.searchsorted(-al,-v,side="right")/len(N)/(i+1) for i,v in enumerate(s)]; m=max([i+1 for i,v in enumerate(fr) if v<=.1],default=0); print("false share by rank",np.round(fr[:40],2).tolist(),"count",m)
    json.dump([dict(rank=i,score=round(s_,3),width=w,counts=i<m,rows=R.tolist(),core=((P+lo)*CM).round(2).tolist()) for i,(s_,w,P) in enumerate(O)],open(sys.argv[1]+".wide.json","w"))
    for i,(s_,w,P) in sorted(enumerate(O),key=lambda x:np.median(x[1][2])):
        if i<max(m,25): print("*" if i<m else " ",i,round(s_,2),"from %.1f to %.1f cm, width %.1f, wanders %.1f"%((np.median(P)+lo)*CM,(np.median(P)+lo+w)*CM,w*CM,(P.max()-P.min())*CM))
