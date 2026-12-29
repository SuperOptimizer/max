# hlist.py MIX.lst OUT.lst [N 2400]: arm H: the hand labels' windows of the mix, the same number a papyrus (its ground once, the rest shared evenly), no Paris 4, no teachers' maps; first what lies after line 9,000 (not read yet)
import sys,collections,numpy as np
T={"pherc0172-s17","pherc0172-s45","pherc0139-w"}; R={"frag1-ir":"Paris 2","frag2-ir":"Paris 2","frag3-ir":"Paris 1","frag4-ir":"Paris 1"}; L=open(sys.argv[1]).read().split("\n")[:-1]; N=int((sys.argv+["2400"])[3]); D=collections.defaultdict(list)
for i,l in enumerate(L):
    t=l.split(); s=t[7].split("/")[-1].removesuffix(".zarr") if t[7]!="-" else "-"
    if s=="-" or s in T or "p4" in s: continue
    D[R.get(s) or s.replace("all-","").split("-")[0]].append((i<9000,i,float(t[6])<4))
n={k:0 for k in D}; left=N
while left>0:
    o=[k for k in D if n[k]<len(D[k])]
    if not o: break
    q=max(1,left//len(o))
    for k in o: a=min(q,len(D[k])-n[k],left); n[k]+=a; left-=a
P=[]
for k,v in sorted(D.items()): v.sort(); w=v[:n[k]]; P+=[i for _,i,_ in w]; print("%-12s %4d of %5d windows, %d read before, %d fine"%(k,len(w),len(v),sum(x[0] for x in w),sum(x[2] for x in w)))
P=np.random.default_rng(43).permutation(P); open(sys.argv[2],"w").write("\n".join(L[i] for i in P)+"\n"); print(len(P),"windows")
