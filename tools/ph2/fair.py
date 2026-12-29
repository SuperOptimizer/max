"""fair.py: on the fine windows, the 2.4 um net as it reads them against the 9.6 um net on the averaged scan (a) and as it was read for the table 'why' (every fourth voxel, not averaged: f)"""
import sys,numpy as np; sys.path.insert(0,"/root/max/tools/ph1"); from unseen import D,auc,at5
def rec(fs,lst):
    K={}
    for f in fs: x=np.fromfile(f,D); x=x[x["item"]<1000]; K.update({tuple(a):h.astype(float) for a,h in zip(x["at"].tolist(),x["h"]) if h.sum()})
    return [K.get(tuple(int(v)+32 for v in l.split()[:3])) for l in open(lst)]
W=[l.split() for l in open("gr/which.txt")]; R=dict(m=rec(["why/m-9000-all.bin"],"gr/f.lst"),f=rec(["why/now-seenx.bin","why/now-newx.bin"],"gr/f.lst"),a=rec(["gr/a-now.bin"],"gr/a.lst"))
for t in ("seen","new","all"):
    I=[i for i in range(len(W)) if (t=="all" or W[i][0]==t) and all(R[v][i] is not None for v in R)]; G=[g for g in sorted({W[i][1] for i in I}) if sum(R["m"][i][0].sum() for i in I if W[i][1]==g)>0]; S={};B={};O={}
    for v in R:
        s=[];b=[];o=[]
        for g in G:
            h=np.array([R[v][i] for i in I if W[i][1]==g]); w=np.random.default_rng(len(h)).integers(0,len(h),(2000,len(h))); q=h.sum(0); z=np.stack([h[k].sum(0) for k in w]); s.append(auc(q[0],q[1])); b.append(auc(z[:,0],z[:,1])); o.append([100*q[0,128:].sum()/q[0].sum(),100*q[1,128:].sum()/q[1].sum(),100*at5(q[0],q[1])])
        S[v]=s;B[v]=np.array(b);O[v]=np.mean(o,0)
    print(t,sum(W[i][1] in G for i in I),"windows",len(G),"volumes",*(f"{v} {np.mean(S[v]):.3f} (ink {O[v][0]:.0f} blank {O[v][1]:.1f} at5 {O[v][2]:.0f})" for v in R),*(f"{x}-{y} {np.mean(S[x])-np.mean(S[y]):+.3f}+-{np.nanstd(np.nanmean(B[x]-B[y],0)):.3f}" for x,y in ("ma","mf","af")))
