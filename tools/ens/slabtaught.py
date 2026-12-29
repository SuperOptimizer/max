"""slabtaught.py JUDGE-THIRDS.tsv OUT.tsv LIST ..: the crops that were taught in the slabs under the bars (or within 3 mm of them) before the slabs became judges: scroll, scan, the middle z y x and the half side of the ground a crop teaches (its core), in voxels of the scan, how often. For the judge: ground within 3 mm of such a core is left out. Also how much of the slab's cross-section is left clean, on a grid of .2 mm, inside the hull of all that was ever taught on the scroll (a lower bound of the papyrus)"""
import sys,collections,numpy as np
from scipy.spatial import Delaunay
R=[l.rstrip("\n").split("\t") for l in open(sys.argv[1]) if l.strip() and l[0]!="#"]; R=[r for r in R if len(r)>3]; C=collections.defaultdict(collections.Counter); H=collections.defaultdict(set); U={}
for f in sys.argv[3:]:
    for l in open(f):
        t=l.split("\t")[-1].split()
        if len(t)<20: continue
        for r in R:
            if "/"+r[0] in t[4]: d=int(t[3]); C[r[0]][tuple(float(x)+d/2 for x in t[:3])+(d/2-32,)]+=1; H[r[0]].add((float(t[1])+d/2,float(t[2])+d/2)); U[r[0]]=float(t[6])
w=open(sys.argv[2],"w"); w.write("# scroll\tscan\tz\ty\tx\thalf side of the taught core\ttimes (voxels of the scan)\n")
for s,_,n,sl in R:
    if s not in U: print(n,s,"never taught in these lists: the whole slab is clean"); continue
    a,b=map(int,sl.split("-")); u=U[s]; m=3000/u; K=[(k,v) for k,v in C[s].items() if k[0]+k[3]+m>a and k[0]-k[3]-m<=b]; [w.write(f"{n}\t{s}\t{k[0]:.0f}\t{k[1]:.0f}\t{k[2]:.0f}\t{k[3]:.0f}\t{v}\n") for k,v in K]
    P=np.array(sorted(H[s])); q=200/u
    if len(P)<4: print(n,s,"too few places for a hull"); continue
    G=np.stack(np.meshgrid(*[np.arange(P[:,i].min(),P[:,i].max()+1,q) for i in (0,1)],indexing="ij"),-1).reshape(-1,2); G=G[Delaunay(P).find_simplex(G)>=0]; Z=np.arange(a,b+1,q); left=0
    for z in Z:
        c=np.ones(len(G),bool)
        for k,_ in K:
            e=max(0,abs(z-k[0])-k[3]); 
            if e>=m: continue
            d=np.maximum(np.abs(G-np.array(k[1:3]))-k[3],0); c&=(d**2).sum(1)+e*e>=m*m
        left+=c.mean()/len(Z)
    print(f"{n} {s}: {len(K)} places taught in or by the slab, {sum(v for _,v in K)} crops; clean share of the slab {left:.2f} (inside a hull of {len(G)*.04/100:.1f} cm2 of cross-section)")
