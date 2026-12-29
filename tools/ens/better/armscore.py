"""armscore.py KIND BASE[+BASE2 ..] NAME=FILE.npz:KEY ..: arms against each other from their pictures alone (ptspic.py's: 2 points a node, 0 not read, else 1 + 254 p). KIND: 0211 or 1447 (what a point measures). The readers' mean is the first file's tea_j.
For each arm: AUC of ink (stretched target over .5) against blank (to .05); r of the answer's logit with the readers' mean; r by the size of the marks (differences of Gaussians, mm); of the readers' blank and ink the share over .5; where every file holds all three readings (nowF, now, nowB) and KEY is nowF also the gap (AUC of the written side less that of both sides) and the share of the readers' blank and ink whose answer 2 to 7 voxels inside the sheet is over .5; and each less the mean of the BASE arms, with paired errors (places of 4.8 mm drawn anew 300 times; for the marks too)"""
import sys,numpy as np; from scipy import ndimage as nd
PX=dict([("0211",37.45e-3),("1447",34.56e-3)])[sys.argv[1]]; BASE=sys.argv[2].split("+"); S=[.05,.1,.2,.4,.8,1.6]; f=lambda v: np.where(v>0,(v.astype("f4")-1)/254,np.nan); LO,HI=.276,.760
def lg(p): p=np.clip(p,.004,.996); return np.log(p/(1-p))
def g(v,s): e=np.isfinite(v); w=nd.gaussian_filter(e.astype("f4"),s); return np.where(e,nd.gaussian_filter(np.where(e,v,0),s)/np.maximum(w,1e-3),np.nan)
A=[a.split("=",1) for a in sys.argv[3:]]; Z={}; T=None; Y={}
for n,p in A:
    p,k=p.rsplit(":",1); z=np.load(p); J=sorted(int(q[4:]) for q in z.files if q.startswith("tea_")); T=T or {j:f(z[f"tea_{j}"]) for j in J}; Z[n]={j:f(z[f"{k}_{j}"]) for j in J}
    if k=="nowF" and f"now_{J[0]}" in z.files and f"nowB_{J[0]}" in z.files: Y[n]=[{j:f(z[f"{q}_{j}"]) for j in J} for q in ("now","nowB")]
J=list(T); E={j:np.all([np.isfinite(T[j])]+[np.isfinite(z[j]) for z in Z.values()],0) for j in J}; b=round(4.8/PX); ID=[];o=0
for j in J: y,x=np.nonzero(E[j]); ID.append(o+y//b*1000+x//b); o+=10**6
ID=np.unique(np.concatenate(ID),return_inverse=True)[1]; G=ID.max()+1; cut=lambda V: np.concatenate([V[j][E[j]] for j in J]); t=cut(T); s=(t-LO)/(HI-LO); I,B=s>.5,s<=.05
def bands(V): Q={j:[g(np.where(E[j],V[j],np.nan),q/PX) for q in S] for j in J}; return [cut({j:Q[j][k]-Q[j][k+1] for j in J}) for k in range(1,5)]
TB=[t]+bands(T); R=np.random.default_rng(1); W=np.stack([np.ones(G)]+[np.bincount(R.integers(0,G,G),minlength=G).astype(float) for _ in range(300)])
def corr(a,c):   # by blocks, for all draws at once
    m=np.stack([np.bincount(ID,q,G) for q in (np.ones(len(a)),a,c,a*a,c*c,a*c)]).astype("f8"); n,x,y,xx,yy,xy=(W@m.T).T; return (xy/n-x*y/n/n)/np.sqrt((xx/n-(x/n)**2)*(yy/n-(y/n)**2))
def auc(p): q=np.rint(p*254).astype(int); h=[(W@np.bincount(ID[m]*255+q[m],minlength=G*255).reshape(G,255)) for m in (B,I)]; b_,i=h; return (i*(np.cumsum(b_,1)-b_/2)).sum(1)/(i.sum(1)*b_.sum(1))
def over(p,m): return (W@np.bincount(ID[m],p[m]>.5,G))/(W@np.bincount(ID[m],minlength=G))
N=["AUC","r logit","r .1-.2","r .2-.4","r .4-.8","r .8-1.6","blank >.5","ink >.5"]; X={}
for n in Z:
    p=cut(Z[n]); X[n]=[auc(p),corr(t,lg(p))]+[corr(a,c) for a,c in zip(TB[1:],bands({j:lg(Z[n][j]) for j in J}))]+[over(p,B),over(p,I)]
    if len(Y)==len(Z): q,i=[np.nan_to_num(cut(v)) for v in Y[n]]; X[n]+=[X[n][0]-auc(q),over(i,B),over(i,I)]
if len(Y)==len(Z): N+=["gap to both sides","inside, blank >.5","inside, ink >.5"]
print("PHerc%s %.1f cm2, %d places, ink %.3f of the sure ground"%(sys.argv[1],E and sum(e.sum() for e in E.values())*(PX/10)**2,G,I.sum()/(I|B).sum())); print("%-14s"%""+"".join("%-24s"%n for n in N)); M=[np.mean([X[n][k] for n in BASE],0) for k in range(len(N))]
for n in Z: print("%-14s"%n+"".join("%-24s"%(("%.3f"%x[0])+("" if n in BASE and len(BASE)==1 else " (%+.3f +- %.3f)"%(x[0]-m[0],(x-m)[1:].std()))) for x,m in zip(X[n],M)))
