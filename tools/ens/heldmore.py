"""heldmore.py PIECES.tsv OUT.lst SET=N ..: more held-back pieces for the row by hand (docs/ink-train.md, "The next long run"): N places of each set, by lot (seed 20261227) among cover.py's crops with 12,000 known cells or more and 5 to 80 % ink, 7.5 mm apart or more on the label's own grid.
Added to a run's far.lst they stay free by 2.5 mm (cover.py, FAR) on every scan of the set; prints how much of the set's labelled face the run loses by that. A run before may have learnt from them: they test what stays, not what is new"""
import sys,collections,numpy as np
src,out=sys.argv[1:3]; want={k+".zarr":int(n) for k,n in (a.split("=") for a in sys.argv[3:])}; r=np.random.default_rng(20261227); G=collections.defaultdict(list); O=[]
for l in open(src):
    k,s,K,I,m=l.rstrip("\n").split("\t")
    if s in want: G[s].append((int(K),int(I),m.split()))
def mid(t): A=np.array(t[8:],float).reshape(3,4); return (A[:,:3]@(np.array(t[:3],float)+float(t[3])/2)+A[:,3])*float(t[6])/abs(np.linalg.det(A[:,:3]))**(1/3)   # (um on the label's grid)
for s,n in want.items():
    P=G[s]; C=[(K,I,t) for K,I,t in P if K>=12000 and .05*K<=I<=.8*K]; got=[]
    for i in r.permutation(len(C)):
        K,I,t=C[i]; c=mid(t)
        if len(got)<n and all(np.abs(c-x).max()>7460 for x in got): got.append(c); O.append(" ".join(t))
    M=np.array([mid(t) for *_,t in P]); W=np.array([K for K,*_ in P],float); D=np.array([np.abs(M-x).max(1) for x in got]); print(s,dict(collections.Counter(t[4].split("/")[-2][:14] for *_,t in P)),len(C),"candidates,",len(got),"taken; lost of its labelled face: %.2f"%(W[(D<3730).any(0)].sum()/W.sum() if got else 0))
open(out,"w").writelines(m+"\n" for m in O)
