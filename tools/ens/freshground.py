"""freshground.py ALL.tsv PAST.lst[,..] OUT.lst SCAN=N .. [SEED 1]: new ground of whole scrolls at 2.4 um, whose pieces the long run otherwise takes only from what lies on the disk (athand.py, PASS): N pieces that no part has seen, from as few label volumes as it takes (each whole scroll's volumes by lot, those with 60 unseen pieces or more; a scan with one volume: neighbouring pieces round places drawn by lot), so that their chunks are shared"""
import sys,collections,numpy as np
a=[x for x in sys.argv[4:] if "=" in x]; r=np.random.default_rng(int(([x for x in sys.argv[4:] if "=" not in x]+["1"])[0])); seen={l.rstrip("\n") for f in sys.argv[2].split(",") for l in open(f)}; P=collections.defaultdict(lambda: collections.defaultdict(list)); W=dict(x.split("=") for x in a); out=[]
for l in open(sys.argv[1]):
    k,s,_,_,m=l.rstrip("\n").split("\t"); c=m.split()[4].split("/scans/")[-1][:14]
    if c in W and k!="hand" and m not in seen: P[c][s].append(m)
for c,V in P.items():
    N=int(W[c]); O=[]
    if len(V)>1:
        for s in r.permutation(sorted(x for x in V if len(V[x])>=60)):
            O+=V[s]
            if len(O)>=N: break
    else:
        L,=V.values(); z=np.array([m.split()[:3] for m in L],float); left=np.ones(len(L),bool)
        while len(O)<min(N,len(L)): q=r.choice(np.flatnonzero(left)); d=np.linalg.norm(z-z[q],axis=1); d[~left]=np.inf; i=np.argsort(d)[:min(150,int(left.sum()))]; left[i]=False; O+=[L[j] for j in i]
    out+=O[:N]; print(c,len(O[:N]),"pieces of",sum(map(len,V.values())),"unseen, volumes",len(V))
open(sys.argv[3],"w").writelines(m+"\n" for m in out)
