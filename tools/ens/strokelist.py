"""strokelist.py: the two lists of the stroke arms, 20,000 crops each: every set with the same number of crops in both, so that only the share of crops that show a pen stroke (strokes.py: .05 mm2 or more of pen-stroke-like marks in the crop) differs: S42 as they come, S60 .60 of all.
Ground: the long run's last part without the published spiral fits, the organisers' segments read by the teachers, Paris 4's 3D map, 0500P2 and all old labels of PHerc0211 (pool.lst), 16,400 crops, by set as they are there; PHerc0211's whole strip (without columns 4 and 8 and the dark patches), 3,600, .18.
In S60 the crops with strokes are drawn with odds K times those of the rest, the same K everywhere, at most 3 visits a crop, a third or half of the run apart; on PHerc0211 the ground of the columns comes twice as often as other strokes"""
import re,os,collections,numpy as np
r=np.random.default_rng(28); MIN=.05
P=[l.rstrip("\n") for l in open("pool.lst")]; R=np.load("pool.npy"); k=[i for i,l in enumerate(P) if "erc0211" not in l and "20261223201402" not in l and R[i,0]>0]; P=[P[i] for i in k]; R=R[k]
C=[l.rstrip("\n") for l in open("cols/pieces.lst")]; Q=np.load("cols/pieces.npy"); k=[i for i in range(len(C)) if Q[i,0]>0]; C=[C[i] for i in k]; Q=Q[k]
name=lambda l: re.sub(r"-z\d+-y\d+-x\d+.*","-boxes",os.path.basename(l.split()[7])[:-5])
# is a crop of PHerc0211 in one of the columns (clear or in parts)?
import sys; sys.path.insert(0,"/root/r0211"); from turnhold import ground; from scipy.spatial import cKDTree
X,g=ground("/root/r0211/unroll.map"); z=np.load("dark0211.npz"); K=z["col"]; c0=int(z["c0"]); weak={0,2,11,12,14,16,99}; q=np.argwhere(~np.isin(K[::4,::4],list(weak)))*4; X0=X[q[:,0],q[:,1]+c0]; X0=X0[np.isfinite(X0).all(1)]; cen=np.array([[float(v)+float(l.split()[3])/2 for v in l.split()[:3]] for l in C]); incol=cKDTree(X0).query(cen,distance_upper_bound=40)[0]<40
S=collections.defaultdict(list); [S[name(l)].append(i) for i,l in enumerate(P)]; n=sum(map(len,S.values())); quota={s:int(16400*len(v)/n) for s,v in S.items()}
for s in sorted(S,key=lambda s: -(16400*len(S[s])/n%1))[:16400-sum(quota.values())]: quota[s]+=1
has=R[:,4]>MIN; h0=Q[:,4]>MIN; print("pool",len(P),"crops with a stroke %.3f; PHerc0211 %d, with a stroke %.3f, in the columns %.3f (of those with a stroke %.3f)"%(has.mean(),len(C),h0.mean(),incol.mean(),h0[incol].mean()))
def deal(idx,w,m,cap):   # m crops out of idx by weight w, none over cap visits
    idx=np.array(idx); w=np.array(w,float); v=np.zeros(len(idx)); left=m
    while left>1e-6 and (v<cap-1e-9).any(): o=v<cap-1e-9; a=left*w*o/(w*o).sum(); a=np.minimum(a,cap-v); v+=a; left=m-v.sum()
    f=np.floor(v).astype(int); e=v-f; x=int(round(m))-f.sum()
    if x>0: u=np.cumsum(e[(p:=r.permutation(len(e)))]); f[p[np.searchsorted(u,(np.arange(x)+r.random())*(u[-1]/x)).clip(0,len(p)-1)]]+=1
    return [i for i,c in zip(idx,f) for _ in range(c)]
def make(K_,colw):
    A=[]; B=[]
    for s,v in S.items(): A+=deal(v,[K_ if has[i] else 1 for i in v],quota[s],3 if quota[s]<=3*len(v) else 99)
    B=deal(range(len(C)),[(K_*(colw if incol[i] else 1)) if h0[i] else 1 for i in range(len(C))],3600,3); return A,B
share=lambda A,B: (has[A].sum()+h0[B].sum())/(len(A)+len(B))
lo=make(1,1); a,b=1.,40.
for _ in range(12):
    m=(a*b)**.5; a,b=(m,b) if share(*make(m,2))<.60 else (a,m)
hi=make((a*b)**.5,2); print("K %.2f"%((a*b)**.5))
def lay(A,B):   # visits of one crop spread over the run
    L=[P[i] for i in A]+[C[i] for i in B]; c=collections.Counter(L); at=[]
    for l,n in c.items(): t=r.random(); at+=[((t+j/n)%1,l) for j in range(n)]
    return [l for _,l in sorted(at)]
for nm,(A,B) in (("S42",lo),("S60",hi)):
    L=lay(A,B); open(nm+".lst","w").writelines(l+"\n" for l in L); v=collections.Counter(L); print(nm,len(L),"crops, with a stroke %.3f, PHerc0211 %.3f of them (in the columns %.3f); different crops %d, visits 1 2 3:"%(share(A,B),len(B)/len(L),incol[B].mean(),len(v)),[sum(x==n for x in v.values()) for n in (1,2,3)],"over",sum(x>3 for x in v.values()))
