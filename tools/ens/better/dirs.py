"""dirs.py SCAN PX_MM READERS.npz NAME=FILE.npz:KEY ..: of the readers' strokes that run level (along the row), upright (along the scroll's axis) and slanting two ways: which share a net marks, with the readers themselves as the yardstick. SCAN names the ground.
A stroke's place and direction: the mean of two readers (stretched .276 to .760, over .5), structure tensor (gradients of .1 mm, gathered over .3 mm), coherence over .6. Against each pair of readers stand the third and every net; the figures are the mean of the three pairs. Every map is cut where it marks 5 % of the pair's blank ground, so none gains by marking more.
found: the share of the strokes over the cut, level / upright / slants. false: of the marks on blank ground that are line-like, the share by their own direction (none preferred: .25 each). broken: on strokes, the part of the map's gradient (.06 mm) that runs along the stroke (a whole stroke: small; dots: .5). Errors: places of 4.8 mm drawn anew 200 times"""
import sys,os,numpy as np; from scipy import ndimage as nd
f=lambda v: np.where(v>0,(v.astype("f4")-1)/254,np.nan); PX=float(sys.argv[2]); Z=np.load(sys.argv[3]); J=sorted({k[3:] for k in Z.files}); R=("v3","v4","st"); A={}
for a in sys.argv[4:]: n,p=a.split("=",1); p,k=p.rsplit(":",1); z=np.load(p); A[n]={j:f(z[f"{k}_{j}"]) for j in J}
RD={n:{j:f(Z[f"{n}_{j}"]) for j in J} for n in R}; OK={j:np.all([np.isfinite(m[j]) for m in (*A.values(),*RD.values())],0) for j in J}
g=lambda v,s: nd.gaussian_filter(v,s/PX); lg=lambda p: np.log(np.clip(p,.004,.996)/(1-np.clip(p,.004,.996)))
def ten(v,k,s,S):   # direction of the line through a point in degrees (0 level, 90 upright), coherence
    gy,gx=np.gradient(g(np.where(k,v,np.median(v[k])),s)); a,b,c=(g(q,S) for q in (gx*gx,gy*gy,gx*gy)); return (np.degrees(.5*np.arctan2(2*c,a-b))+90)%180,np.hypot(a-b,2*c)/np.maximum(a+b,1e-12)
cl=lambda a: (np.round(a/45)%4).astype(int); D=("level","slant /","upright","slant \\"); rng=np.random.default_rng(1); out={}; b=round(4.8/PX)
G0=0; ID={}
for j in J: h,w=OK[j].shape; ID[j]=G0+(np.arange(h)//b)[:,None]*(w//b+1)+(np.arange(w)//b)[None]; G0=ID[j].max()+1
W=np.concatenate([np.ones((1,G0)),np.stack([np.bincount(rng.integers(0,G0,G0),minlength=G0) for _ in range(200)])])
own={n:{j:ten(lg(np.nan_to_num(m[j],nan=.02)),OK[j],.1,.3) for j in J} for n,m in (*A.items(),*RD.items())}
def broken(v,k,th): gy,gx=np.gradient(g(np.where(k,v,np.median(v[k])),.06)); t=np.radians(th); al=(gx*np.cos(t)+gy*np.sin(t))**2; return al,gx*gx+gy*gy
size=np.zeros(4)
for x in R:   # the pair without x
    T={j:np.mean([RD[n][j] for n in R if n!=x],0) for j in J}; s={j:(T[j]-.276)/(.76-.276) for j in J}; th={j:ten(np.nan_to_num(T[j]),OK[j],.1,.3) for j in J}
    ST={j:OK[j]&(s[j]>.5)&(th[j][1]>.6) for j in J}; BL={j:OK[j]&(s[j]<=.05) for j in J}; size+=[sum((ST[j]&(cl(th[j][0])==d)).sum() for j in J)*(PX/10)**2/3 for d in range(4)]
    for n,m in (*A.items(),(x,RD[x])):
        cut=np.quantile(np.concatenate([m[j][BL[j]] for j in J]),.95); F=np.zeros((4,2,G0)); E=np.zeros((4,2,G0)); C=np.zeros((4,G0))
        for j in J:
            d=cl(th[j][0]); hit=m[j]>cut; al,al2=broken(lg(np.nan_to_num(m[j],nan=.02)),OK[j],th[j][0]); a,co=own[n][j]; fa=BL[j]&hit&(co>.6)
            for q in range(4):
                k=ST[j]&(d==q); F[q,0]+=np.bincount(ID[j][k],hit[k],G0); F[q,1]+=np.bincount(ID[j][k],minlength=G0); E[q,0]+=np.bincount(ID[j][k],al[k],G0); E[q,1]+=np.bincount(ID[j][k],al2[k],G0); C[q]+=np.bincount(ID[j][fa&(cl(a)==q)],minlength=G0)
        v=np.concatenate([(F[:,0]@W.T)/np.maximum(F[:,1]@W.T,1),(C@W.T)/np.maximum((C@W.T).sum(0),1),(E[:,0]@W.T)/np.maximum(E[:,1]@W.T,1e-9)]); out.setdefault("a reader" if n in R else n,[]).append(v)
print(f"{sys.argv[1]}: {sum(o.sum() for o in OK.values())*(PX/10)**2:.1f} cm2; the pairs' strokes, cm2: "+", ".join(f"{D[q]} {size[q]:.2f}" for q in (0,2,1,3))); p=lambda v: "%.2f"%v[0]+" +- %.2f"%v[1:].std()
print("%-12s %-54s %-34s %s"%("","found: level, upright, slants; upright less level","false: level upright slants","broken: level upright slants"))
for n,v in out.items():
    v=np.mean(v,0); sl=(v[1]+v[3])/2; print("%-12s %s  %s  %s   %-16s %.2f %.2f %.2f                    %.2f %.2f %.2f"%(n,p(v[0]),p(v[2]),p(sl),p(v[2]-v[0]),v[4,0],v[6,0],(v[5,0]+v[7,0]),v[8,0],v[10,0],(v[9,0]+v[11,0])/2))
