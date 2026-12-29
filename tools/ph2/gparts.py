"""gparts.py: the parts of the measured coarse look, on the places not reached: f (why/), a..g (gp/), r (gr/), by both nets: the mean over the four scrolls' label volumes, and each less a, with errors paired by windows"""
import sys,os,numpy as np; sys.path.insert(0,"/root/max/tools/ph1"); from unseen import D,auc,at5
def rec(fs,lst):
    K={}
    for f in fs:
        if os.path.exists(f): x=np.fromfile(f,D); x=x[x["item"]<1000]; K.update({tuple(a):h.astype(float) for a,h in zip(x["at"].tolist(),x["h"]) if h.sum()})
    return [K.get(tuple(int(v)+32 for v in l.split()[:3])) for l in open(lst)]
W=[l.split()[1].split("/")[-1][6:-5] for l in open("gp/which.txt")]; V="fagcedbr"; T=dict(f="as it is",a="averaged",g="blur, noise",c="blur",e="noise",d="curve",b="all three",r="real coarse")
for n in ("m-9000","now"):
    R={v:rec([f"gp/{v}-{n}.bin"],f"gp/{v}.lst") for v in "abcdeg"}; R["f"]=rec(["why/m-9000-all.bin"] if n=="m-9000" else ["why/now-newx.bin"],"gp/f.lst"); R["r"]=rec([f"gr/r-{n}.bin"],"gp/r.lst")
    if n=="now": q=rec(["gr/a-now.bin"],"gr/a.lst"); q2=rec(["gr/b-now.bin"],"gr/b.lst"); F=[l for l in open("gr/f.lst")]; P=[F.index(l) for l in open("gp/f.lst")]; R["a"]=[q[i] for i in P]; R["b"]=[q2[i] for i in P]
    v0=[v for v in V if sum(h is not None for h in R[v])>10]; ok=[i for i in range(len(W)) if all(R[v][i] is not None for v in v0)]; G=sorted(set(W)); S={};B={};O={}
    for v in v0:
        s=[];b=[];o=[]
        for g in G:
            m=[i for i in ok if W[i]==g]; h=np.array([R[v][i] for i in m]); w=np.random.default_rng(len(m)).integers(0,len(m),(2000,len(m))); q=h.sum(0); z=np.stack([h[k].sum(0) for k in w]); s.append(auc(q[0],q[1])); b.append(auc(z[:,0],z[:,1])); o.append([100*q[0,128:].sum()/q[0].sum(),100*q[1,128:].sum()/q[1].sum(),100*at5(q[0],q[1])])
        S[v]=s;B[v]=np.array(b);O[v]=np.mean(o,0)
    print(n,len(ok),"places",G)
    for v in v0: print(f"{v} {T[v]:12s}",*("%.3f"%x for x in S[v]),"mean %.3f"%np.mean(S[v]),"less a %+.3f +- %.3f"%(np.mean(S[v])-np.mean(S["a"]),np.nanstd((B[v]-B["a"]).mean(0))),"ink %.0f %% blank %.1f %% at 5 %% %.0f"%tuple(O[v]))
