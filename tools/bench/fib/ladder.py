"""ladder.py N.wide.json LO HI [DRAWS]: do the lines stand at even distances? (docs/fibre.md, 14)"""
import sys, json, numpy as np
f,lo,hi=sys.argv[1],float(sys.argv[2]),float(sys.argv[3]); nd=int(sys.argv[4]) if len(sys.argv)>4 else 1000; SG=.7; SP=8*1.01**np.arange(int(np.log(35/8)/np.log(1.01))+1); DR=np.linspace(-.2,.2,9); L=hi-lo; M=(lo+hi)/2
O=[o for o in json.load(open(f)) if o["counts"]]; x=np.array([np.interp(1384,o["rows"],o["core"])+o["width"]*.0974/2 for o in O]); k=(x>=lo)&(x<=hi); x=np.sort(x[k]); g=np.random.default_rng(8)
def best(X):   # X [draw][line] -> score [draw][spacing], and phase, drift
    B=np.full((len(X),len(SP)),-9.,"f4"); W=np.zeros((len(X),len(SP),2),"f4")
    for i,d in enumerate(SP):
        ph=np.arange(0,d,.25)/d; e2=np.sqrt(np.pi*2)*SG/d; v=np.sqrt(np.pi)*SG/d-e2*e2
        for r in DR:   # rung number as a function of the way: spacing d(1+r(x-M)/L)
            u=np.log1p(r*(X-M)/L)*L/(r*d) if r else (X-M)/d; loc=d*(1+r*(X-M)/L); q=(u[:,:,None]-ph)%1; q=np.minimum(q,1-q)*loc[:,:,None]; s=(np.exp(-q*q/2/SG/SG).sum(1)-X.shape[1]*e2)/np.sqrt(X.shape[1]*v); j=s.argmax(1); m=s[np.arange(len(X)),j]; t=m>B[:,i]; B[t,i]=m[t]; W[t,i,0]=ph[j[t]]; W[t,i,1]=r
    return B,W
def rnd():
    b=np.floor(x/100); 
    while True:
        y=np.array([g.uniform(max(q*100,lo),min(q*100+100,hi)) for q in b]); y.sort()
        for _ in range(200):
            bad=np.where(np.diff(y)<2)[0]
            if not len(bad): return y
            i=bad[0]+int(g.integers(2)); q=np.floor(y[i]/100); y[i]=g.uniform(max(q*100,lo),min(q*100+100,hi)); y.sort()
A,W=best(x[None]); N=np.concatenate([best(np.stack([rnd() for _ in range(100)]))[0] for _ in range(nd//100)]); mx=N.max(1); a=A[0]; o=np.argsort(-a); print(len(x),"lines; best score %.2f at %.1f cm; draws' best: middle %.2f, .95 %.2f; share of draws as good %.3f"%(a.max(),SP[a.argmax()],np.median(mx),np.quantile(mx,.95),(mx>=a.max()).mean()))
seen=[]
for i in o:
    if all(abs(np.log(SP[i]/s))>.05 for s in seen):
        seen.append(SP[i]); print("  %.1f cm score %.2f drift %+.2f p at this spacing alone %.3f"%(SP[i],a[i],W[0,i,1],(N[:,i]>=a[i]).mean()))
    if len(seen)>=8: break
i=a.argmax(); d,ph,r=SP[i],W[0,i,0],W[0,i,1]; n=np.arange(-60,60); R=M+((np.exp((n+ph)*d*r/L)-1)*L/r if r else (n+ph)*d); R=R[(R>=lo)&(R<=hi)]; print("rungs",[(round(float(q),1),round(float(x[abs(x-q).argmin()]-q),1)) for q in R])
