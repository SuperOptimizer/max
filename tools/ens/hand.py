# hand.py MIX.lst OUT.lst: hand labels on 0172 and 0139 that no arm reads (lines past 11,400 of the mix), whole on disk: 60 places at 7.9 um, 60 at 9.4 um, 40 at 2.4 um; the check whether the ensemble's arm learns ink or fibres
import sys,os,numpy as np
L=open(sys.argv[1]).read().split("\n")[11400:-1]; r=np.random.default_rng(20261226); D={}
def ok(t):
    if os.environ.get("ANY"): return True   # (what is not at hand is fetched afterwards)
    d=t[4].rsplit("/",1)[0]
    if d not in D: D[d]=set(map(tuple,np.loadtxt(d+".done",int,ndmin=2).tolist()))
    o=np.array(t[:3],int); a=np.maximum(o-32,0)//128; b=(o+int(t[3])+31)//128; return all(tuple(int(v) for v in a+k) in D[d] for k in np.ndindex(*(b-a+1)))
O=[]
for s,scan,n in (("pherc0172-nader-chen","20261206143101",60),("all-pherc0139-v4","20261223220525",60),("all-pherc0139-v4","20260102150214",40)):
    x=[l for l in L if "/"+s+".zarr" in l and scan in l]; x=[x[i] for i in r.permutation(len(x))]; P=[]; Q=[]
    for l in x:
        t=l.split(); c=np.array(t[:3],float)+int(t[3])/2
        if any(np.abs(c-q).max()<.4*int(t[3]) for q in Q) or not ok(t): continue
        P.append(l); Q.append(c)
        if len(P)==n: break
    print(s,scan,len(x),"lines,",len(P),"taken"); O+=P
open(sys.argv[2],"w").write("\n".join(O)+"\n")
