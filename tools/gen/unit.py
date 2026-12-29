"""unit.py UNITS.json RUNS BASE ARM.. [--known A,B,..]: the table of trials that all start from one old net (tools/gen/fromq.sh). By unit the AUC of ink against the written face's blank; the mean over the units new to that net and over those it knows; an arm less BASE with the error over the new units and that of their places"""
import sys,json; A=sys.argv[1:]; K="0841,0009b,1667,0139,p4"
if "--known" in A: i=A.index("--known"); K=A[i+1]; del A[i:i+2]
K=K.split(","); sys.argv=["score.py",*A[:2]]; import numpy as np,score as S
def one(a):
    r=S.run(f"{A[1]}/{a}"); o={}
    if not r: return None
    for n,v in r.items(): o.setdefault("frag" if n.startswith("frag") else n,[]).append(v[:4])
    return {k:[np.mean([x[i] for x in v],0) for i in range(4)] for k,v in o.items()}
def arm(a): L=[x for x in map(one,a.split("+")) if x]; return {k:[np.mean([x[k][i] for x in L],0) for i in range(4)] for k in L[0]} if L else None
b=arm(A[2]); N=[k for k in b if k not in K]
print(f"{'arm':18s} new     known   blank>.5 | new less {A[2]} +-units +-places up/down, blank | "+" ".join(k.rjust(6) for k in N+K))
for a in A[2:]:
    t=arm(a)
    if not t: print(a,"nothing yet"); continue
    M=lambda k,i:np.mean([t[x][i] for x in k]); d=np.array([t[x][0]-b[x][0] for x in N]); f=np.array([t[x][3]-b[x][3] for x in N]); bs=np.mean([t[x][1]-b[x][1] for x in N],0).std(); n=len(N)**.5
    print(f"{a[-18:]:18s} {M(N,0):.4f}  {M(K,0):.4f}  {M(N,3)*100:4.1f}%   | {d.mean():+.4f} +-{d.std(ddof=1)/n:.4f} +-{bs:.4f} {(d>0).sum()}/{(d<0).sum()} {f.mean()*100:+.1f}+-{f.std(ddof=1)/n*100:.1f}% | "+" ".join((f"{t[k][0]:.3f}" if a==A[2] else f"{t[k][0]-b[k][0]:+.3f}").rjust(6) for k in N+K))
