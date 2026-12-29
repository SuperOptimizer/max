"""stepjudge.py K.npz (versus.py --dump): between neighbouring published windings, does our turn number rise by one too? For comparing only. A pair whose windings begin half a turn apart, or one that repeats the sheet before it, says nothing. By pair: share of ground where ours rises by 1, 0 (they have a sheet more), 2 (we have one more); where theirs lie closer than 60 um on one another (one sheet twice) apart"""
import sys, numpy as np
from scipy.spatial import cKDTree
D=np.load(sys.argv[1]); N=sorted({k[:4] for k in D.files}); S=np.zeros(5); B=[]
bz=np.arange(1500,8501,1000)
for a,b in zip(N,N[1:]):
    Pa,Pb=D[a+"_P"],D[b+"_P"]; Ka,Kb,Ua,Ub=D[a+"_K"],D[b+"_K"],D[a+"_U"],D[b+"_U"]; d,j=cKDTree(Pb).query(Pa); g=np.minimum(D[a+"_g"],D[b+"_g"][j]); m=(d<45)&np.isfinite(Ka)&np.isfinite(Kb[j])&(g>=2)
    # the number each gives at the two points: theirs = winding + part of the turn; ours = theirs + K; the step across the gap
    s=1+np.rint(Kb[j]-Ka)+0*Ua; far=d*9.362>=60; q=lambda k:(s[m&k]) ; r=q(far); c=[(r==v).mean() for v in (1,0,2)]; n=len(r); S+=[ (r==1).sum(),(r==0).sum(),(r==2).sum(),len(r),(m&~far).sum()]
    z=Pa[:,0]; print(f"{a}-{b[1:]} n {n:6d} by one {c[0]:.2f}, none {c[1]:.2f}, two {c[2]:.2f}; close {(m&~far).sum()/max(m.sum(),1):.2f}, of these none {(q(~far)==0).mean():.2f} | none by z:", *[f"{((s==0)&m&far&(z>=l)&(z<l+1000)).sum()/max((m&far&(z>=l)&(z<l+1000)).sum(),1):.2f}" for l in bz[:-1]])
print("all: by one %.3f, none %.3f, two %.3f of %d; closer than 60 um %d"%(*(S[:3]/S[3]),S[3],S[4]))
