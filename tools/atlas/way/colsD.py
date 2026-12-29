"""colsD.py: WRITING0211, the columns, D and C2: letter-high shapes that stand side by side in threes or more (groups.py's rule and settings), for every 5 cm of the strip on the core side; and on the lot's ground core against outer side"""
import sys,numpy as np,scipy.ndimage as ndi; sys.path[:0]=["strips"]; from win import *
PX=18.724e-3
def shapes(m,ok,thr=127.5,hmin=1.3,hmax=3.3,wmax=4.,dy=.8,gap=2.5,px=PX):
    b=ndi.binary_opening((m>=thr)&ok,iterations=4); L,n=ndi.label(b,np.ones((3,3))); S=[]
    for s in ndi.find_objects(L):
        h,w=(s[0].stop-s[0].start)*px,(s[1].stop-s[1].start)*px
        if hmin<=h<=hmax and .3<=w<=wmax: S.append(((s[0].start+s[0].stop)/2*px,s[1].start*px,s[1].stop*px))
    if not S: return 0,0,0
    S=np.array(sorted(S,key=lambda t:t[1])); N=len(S); f=np.ones(N,int); g=np.ones(N,int); A=(abs(S[:,None,0]-S[None,:,0])<=dy)&(S[:,None,1]-S[None,:,2]>=-.3)&(S[:,None,1]-S[None,:,2]<=gap)&(np.arange(N)[:,None]>np.arange(N)[None])
    for i in range(N):
        j=np.flatnonzero(A[i]); f[i]=1+(f[j].max() if len(j) else 0)
    for i in range(N-1,-1,-1):
        j=np.flatnonzero(A[:,i]); g[i]=1+(g[j].max() if len(j) else 0)
    q=f+g-1; return N,int((q>=3).sum()),int((q>=5).sum())
def half(v):
    v=v[:v.shape[0]//2*2,:v.shape[1]//2*2]; k=np.isfinite(v); q=np.where(k,v,0).reshape(v.shape[0]//2,2,-1,2); n=k.reshape(q.shape).sum((1,3)); return q.sum((1,3))/np.maximum(n,1)*255,n==4
s=Strip("0211"); U=np.load("strips/0211/geo/turns.npy"); a=(9.362e-4)**2; o=open("strips/0211/shapes.tsv","w"); print("cm_from\tcm_to\tcolumn_from\tcolumn_to\tturn_from\tturn_to\tread_cm2\tmarked_share\tshapes\tin_threes\tin_fives\tlot_cm2\tlot_core_in_threes\tlot_outer_in_threes",file=o,flush=True); T=np.zeros(5)
for i in range(0,107):
    c0,c1=int(round(i*5/.0074896)),int(round((i+1)*5/.0074896)); c0,c1=max(c0,700),min(c1,71000)
    if c1<=c0: continue
    V=s.get(c0,c1,0,1933,"core"); k=np.isfinite(V); m,ok=half(V); q=shapes(m,ok); W=s.get(c0,c1,0,1933,"outer"); b=k&np.isfinite(W); L=[0,0,0]
    if b.sum()*a>3: x,y=half(np.where(b,V,np.nan)),half(np.where(b,W,np.nan)); L=[b.sum()*a,shapes(*x)[1],shapes(*y)[1]]; T+=[L[0],L[1],L[2],shapes(*x)[2],shapes(*y)[2]]
    print(f"{i*5}\t{i*5+5}\t{c0}\t{c1}\t{U[c0]:.1f}\t{U[min(c1,len(U)-1)]:.1f}\t{k.sum()*a:.1f}\t{(V[k]>.5).mean() if k.any() else 0:.4f}\t{q[0]}\t{q[1]}\t{q[2]}\t{L[0]:.1f}\t{L[1]}\t{L[2]}",file=o,flush=True)
print("lot ground cm2 %.0f; in threes core %d outer %d; in fives core %d outer %d"%tuple(T))
