"""lens.py WALLS.npz WALLVOTE (.npz, .tsv) MESH-nodes.npz [against | confirmed]: how much ground lies between two wrong steps (docs/unroll.md): at the walls of the blocks that both halves of the fibres speak against (or, as a control, both back), does our count step against the published sheets that cross them, by what the other solve asks or by another number, and how large is the smaller of the two pieces of the sheet beside such a step"""
import sys, numpy as np
WALLS,WV,MESH=sys.argv[1:4]; KIND=sys.argv[4] if len(sys.argv)>4 else "against"
from scipy.ndimage import label
R,n=(lambda z: (z["R"],len(z["own"])))(np.load(WALLS)); W=np.load(WV+".npz"); node,at=W["node"],W["at"]; T=[l.split("\t") for l in open(WV+".tsv").read().splitlines()]
M=np.load(MESH); sh,row,col,pa,off=[M[k] for k in ("sheet","row","col","patch","off")]; A1=25*2.304e-5
def half(z):
    if len(z)<20: return 0.
    lo=z[:,2]; lot=np.unique(np.floor(z[:,5])*1e5+z[:,6]//934+z[:,4]*5e4,return_inverse=True)[1]; c=lo-lo.mean(); return lo.sum()/max((np.bincount(lot,c)**2).sum()/max((c**2).sum(),1e-9),1)
first={}; P=list(dict.fromkeys(t[0] for t in T)); BL=[]
for i,t in enumerate(T):
    p=P.index(t[0]); first.setdefault(p,i); z=R[(R[:,0]==p)&(R[:,1]==i-first[p])]; e=np.floor(z[:,5])%2==0
    k=(half(z[e]),half(z[~e]))
    if t[11]==KIND and (max(k)<=-3 if KIND=="against" else min(k)>=3): BL.append((float(t[1]),i,int(t[4]),z))
print(len(BL),"blocks",round(sum(b[0] for b in BL),1),"cm2")
onsheet=np.zeros(n,bool); onsheet[pa]=True; near=np.zeros(n,bool); near[np.clip((pa[:,None]+np.arange(-1,2)).ravel(),0,n-1)]=True
step=np.sqrt(2.304e-5)*5*10; G=max(int(5/step),1); print("node spacing mm",round(step,3),"gap nodes",G)
start=np.r_[0,np.nonzero(np.diff(sh))[0]+1,len(sh)]; seen={}; tot=[]; res=[]; cov=[0,0]; cr=dict(right=0,asked=0,other=0)
grids=[]
for a,b in zip(start[:-1],start[1:]):
    r,c=row[a:b]//5,col[a:b]//5; r=r-r.min()+1; c=c-c.min()+1; g=np.full((r.max()+2,c.max()+2),-1,"i4"); g[r,c]=np.arange(a,b); grids.append(g)
lab=[]; AR=[]; TC=[]   # pieces: the same off, gaps up to G bridged by filling nearest along rows
from scipy.ndimage import distance_transform_edt
for g in grids:
    q=0; k=g>=0; d,(iy,ix)=distance_transform_edt(~k,return_indices=True); f=g[iy,ix]; ok=d<=G/2; o=np.where(ok,off[f],-128).astype(int); L=np.zeros(g.shape,int); q=0
    for v in np.unique(o[ok]): l,m=label(o==v); L[l>0]=l[l>0]+q; q+=m
    lab.append(L); far=np.pad(~ok,1,constant_values=True); out=(label(far)[0]==1); e4=np.zeros_like(out); e4[1:]|=out[:-1]; e4[:-1]|=out[1:]; e4[:,1:]|=out[:,:-1]; e4[:,:-1]|=out[:,1:]; e4=e4[1:-1,1:-1]
    AR.append(np.bincount(L[k],minlength=q+1)*A1); t_=np.zeros(q+1,bool); t_[L[e4]]=True; TC.append(t_)
tw=ts=0; pieces={}
for cm,i,dl,z in BL:
    inb=np.zeros(n,bool); inb[node[at[i]:at[i+1]]]=True; IN=inb[pa]; nz=len(z); ab=z[:,[10,11]].astype("i8"); s=near[ab].any(1); tw+=nz; ts+=int(s.sum()); c3=dict(right=0,asked=0,other=0); mine=[]
    for q,g in enumerate(grids):
        a,b=start[q],start[q+1]; I=IN[a:b]
        if not I.any() or I.all(): continue
        k=g>=0; gi=np.where(k,IN[np.maximum(g,0)],False)
        for ax in (0,1):
            gg=g if ax==0 else g.T; LL=lab[q] if ax==0 else lab[q].T
            r_,u=np.nonzero(gg>=0); 
            if len(u)<2: continue
            nn=gg[r_,u]; h=(r_[1:]==r_[:-1])&(u[1:]-u[:-1]<=G)&(IN[nn[1:]]!=IN[nn[:-1]]); na,nb=nn[:-1][h],nn[1:][h]; la,lb=LL[r_[1:][h],u[:-1][h]],LL[r_[1:][h],u[1:][h]]; sw=IN[na]; na,nb=np.where(sw,nb,na),np.where(sw,na,nb); la,lb=np.where(sw,lb,la),np.where(sw,la,lb)
            d=off[nb].astype(int)-off[na].astype(int); c3["right"]+=int((d==0).sum()); c3["asked"]+=int((d==-dl).sum()); c3["other"]+=int(((d!=0)&(d!=-dl)).sum()); w=d!=0; mine+=[(q,)+tuple(v) for v in np.unique(np.c_[la[w],lb[w]],axis=0).tolist()]
    for v in c3: cr[v]+=c3[v]
    for q,la_,lb_ in set(mine):
        l=min((AR[q][l_],bool(TC[q][l_]),l_) for l_ in (la_,lb_)); pieces[(q,l[2])]=(l[0],l[1],i)
    res.append((cm,dl,nz,int(s.sum()),c3,len(set(mine))))
print("wall places",tw,"touched by sheets",ts,"crossings",cr)
c_=cr["right"]+cr["asked"]+cr["other"]; print("wrong at %.3f of the crossings, as asked %.3f"%(1-cr["right"]/c_,cr["asked"]/c_))
for r in res[:0 if KIND!="against" else 99]: print(f"  {r[0]:7.1f} cm2 asked {r[1]:+d}: wall places {r[2]}, on sheets {r[3]}; crossings {r[4]}, pairs of pieces {r[5]}")
a=np.array([p[0] for p in pieces.values()]); t=np.array([p[1] for p in pieces.values()]); big=a>=.01
print(f"pieces {len(a)}, over .01 cm2 {big.sum()}; reach the sheet's edge {t[big].mean():.2f}; median {np.median(a[big]):.3f} cm2, by ground {np.sort(a)[::-1][np.searchsorted(np.cumsum(np.sort(a)[::-1]),a.sum()/2)]:.2f}; quartiles {np.round(np.quantile(a[big],[.25,.75,.9]),3)}; largest {np.round(np.sort(a)[::-1][:8],2)}; sum {a.sum():.1f} cm2 (inside {a[~t].sum():.1f}); times {tw/max(ts,1):.1f}: {a.sum()*tw/max(ts,1):.0f} cm2")

print(f"ground a wall place touched {a.sum()/max(ts,1):.3f} cm2; inside the sheets alone {a[~t].sum()/max(ts,1):.4f}")
