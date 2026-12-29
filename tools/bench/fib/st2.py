"""st2.py OUT DRAWS C0 C1 [opts]: straight upright bands where the sheet is thick at every height (docs/fibre.md, 14): column at half height, lean, width; score: the middle contrast over 8 stretches of height against their scatter"""
import sys, json, numpy as np, warnings; warnings.simplefilter("ignore")
from concurrent.futures import ProcessPoolExecutor
from wide import CM,grid,level; from both import turns
WD=(6,8,10,13,16,20,25,30); LEAN=np.arange(-26,27,2); NB=8
KW=dict(per=1,side=10,reg=.5,min=5); 
def score(u,R,kw):
    k=np.isfinite(u); v=np.where(k,np.clip(u,-1,1.2),0); h,n=u.shape; y=(R-1384)/2768.; B=np.minimum((R*NB/2768).astype(int),NB-1); c=np.arange(n); P=lambda a:np.pad(np.cumsum(a,-1),((0,0),)*(a.ndim-1)+((1,0),)); O=np.full((len(WD),len(LEAN),n),np.nan,"f4"); sd=kw["side"]
    for i,l in enumerate(LEAN):
        S=np.zeros((NB,n)); K=np.zeros((NB,n))
        for r in range(h): d=int(round(l*y[r])); S[B[r]]+=np.roll(v[r],-d); K[B[r]]+=np.roll(k[r],-d)
        cn=np.bincount(B,minlength=NB)[:,None]; S,K=P(S),P(K)
        def m(a,b): i0,j=np.clip(c+a,0,n),np.clip(c+b,0,n); q=K[:,j]-K[:,i0]; return np.where(q>=.35*cn*(b-a),(S[:,j]-S[:,i0])/np.maximum(q,1),np.nan)
        for iw,w in enumerate(WD):
            x=m(0,w)-np.fmax(m(-sd,0),m(w,w+sd)) if kw.get("max") else m(0,w)-.5*(m(-sd,0)+m(w,w+sd)); s0=np.nanstd(x); q=np.isfinite(x).sum(0); s=np.nanstd(x,0); O[iw,i]=np.where(q>=kw["min"],np.nanmean(x,0)*np.sqrt(np.maximum(q,1))/np.sqrt(s*s*(1-kw["reg"])+s0*s0*kw["reg"]),np.nan)
    return O
def lines(Z,top=100,least=2.):
    z=np.where(np.isfinite(Z),Z,-9); b=z.max((0,1)).copy(); O=[]
    while len(O)<top:
        c=int(b.argmax())
        if b[c]<least: break
        w,l=np.unravel_index(z[:,:,c].argmax(),z.shape[:2]); O.append((float(b[c]),int(WD[w]),int(LEAN[l]),c)); b[max(c-20,0):c+21]=-9
    return O
def init(u,R,kw): global UU,RW,Q; UU,RW,Q=u,R,kw
def draw(seed):
    g=np.random.default_rng(seed); Y=UU.copy(); B=np.minimum((RW*NB/2768).astype(int),NB-1)
    for b in range(NB): Y[B==b]=np.roll(UU[B==b],int(g.integers(30,301)*g.choice([-1,1])),1)
    return [o[0] for o in lines(score(Y,RW,Q))]
def go(out,nd,lo,hi,kw,show=True):
    w=np.fromfile("wind.f4","<f4"); R,t=grid(); u=level(t); u=turns(u,w) if kw["per"] else u; a,b=int(lo/CM),int(hi/CM); u=u[:,a:b]; O=lines(score(u,R,kw)); s=np.array([o[0] for o in O])
    with ProcessPoolExecutor(8,initializer=init,initargs=(u,R,kw)) as e: N=list(e.map(draw,range(nd)))
    al=np.sort(np.concatenate([np.array(x) for x in N]))[::-1]; fr=[np.searchsorted(-al,-v,side="right")/len(N)/(i+1) for i,v in enumerate(s)]; m=max([i+1 for i,v in enumerate(fr) if v<=.1],default=0); tw=lambda c:float(np.interp(c/.00749,np.arange(len(w)),w)); kn=[i for i,o in enumerate(O) if abs((o[3]+a)*CM-78.2)<1.2]; print(kw,"count",m,"known join's rank",kn,"false share",np.round(fr[:30],2).tolist(),flush=True)
    if out: json.dump([dict(rank=i,score=round(s_,3),width=w_,lean=l,counts=i<m,rows=R.tolist(),core=((c+a+l*(R-1384)/2768.)*CM).round(2).tolist()) for i,(s_,w_,l,c) in enumerate(O)],open(out+".wide.json","w"))
    if show:
        for i,(s_,w_,l,c) in sorted(enumerate(O),key=lambda x:x[1][3]):
            if i<max(m,24): print("*" if i<m else " ",i,round(s_,2),"core edge %.1f cm, width %.1f, lean %.1f cm, turn %.2f"%((c+a)*CM,w_*CM,l*CM,tw((c+a)*CM)))
if __name__=="__main__":
    if sys.argv[1]=="try":
        for d in (dict(),dict(per=0),dict(max=1),dict(max=1,per=0),dict(reg=.2),dict(reg=1.),dict(side=15),dict(side=7)): go(None,20,0,300,{**KW,**d},False)
    else: go(sys.argv[1],int(sys.argv[2]),float(sys.argv[3]),float(sys.argv[4]),{**KW,**(eval(sys.argv[5]) if len(sys.argv)>5 else {})})
