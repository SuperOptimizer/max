"""rule8.py NET START: may the run go on after the mixed part? Written 28 December 2026, 22:15 UTC, before that part's first step; reads top/r7-NET.txt, top/e-NET.txt and the start's own look, prints a line that begins with RULE8
The part: 2,836 windows at most (as many as the second), from the start weights or from the mean of start and d0c; all dense volumes that stand, none over a quarter of the dense windows, the scroll drawn by lot; hand labels .20, ATLAS patches of 19 scrolls .10, Paris 4 at 2.4 um .02
28 December: after it "the never-taught pair and Paris 4 must stand within one error of the start or above it, else the run ends there, the machine goes back". START is av8-07 whatever the part began from, so that no debt is hidden. In numbers, z a difference by its own paired error:
  pair      PHerc0306B and PHerc0343, no net of this line was ever taught on them. Three figures: mean AUC of both by the hands' labels in 72 blocks, r under 1.75 mm against the readers' mean on 0306B, the same on 0343. Their z's (none counted over +2, so that one gain hides no loss) summed by the root of three: -1 or more
  paris4    AUC of the four held-out boxes, paired box by box, the error at least .01: z -1 or more
GO: both. END: one of them under. A figure that is missing: END unless it can be read again. A net that has truly lost nothing is ended by this in about 3 of 10 cases: it is meant to be strict
Beside it, for the eye and not for the rule: ground of taught scrolls that was held out (1447's letters, 0139's upper third). Gain there of two errors in neither: say so before more is spent
The pair helps to choose the start weights of this part too: it is no longer an untouched judge, and every table says so. w029, segment 46527 and Fragment 5 stay unread"""
import re,sys,os
n,s=sys.argv[1:3]; H="/root/arm/"; rd=lambda f: open(f).read() if os.path.exists(f) else ""; T=rd(f"{H}top/r7-{n}.txt"); X=rd(f"{H}top/e-{n}.txt"); F=r"([+-]?[\d.]+) ?\+- ?([\d.]+)"
def r(k):   # r of NET less START: from the line of pairs, else from the judge's own table (fourth figure of "less START", the third is r)
    m=re.search(rf"^STROKE {k}: {n} less {s} r {F}",T,re.M)
    if m: return float(m[1]),float(m[2])
    for b in re.split(r"^(?=\S+: \d+ places)",T,flags=re.M):
        m=b.startswith(k+":") and re.search(rf"^  {n}\s.*less {s} {F}, {F}, {F}",b,re.M)
        if m: return float(m[5]),float(m[6])
def boxes(a):
    m=re.search(rf"^(?:P4H {a}: )?{a}\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)",rd(f"{H}top/e-{a}.txt")+"\n"+rd(f"{H}un/look-{a}.txt"),re.M); return [float(x) for x in m.groups()[1:]] if m else None
m=re.search(rf"^\s+MEAN\s+[\d.]+\s+less first {F}",X,re.M); P={"hands' AUC":(float(m[1]),float(m[2])) if m else None,"0306B r":r("c306"),"0343 r":r("c343")}; A,B=boxes(n),boxes(s); say=lambda v: "not read" if v is None else "%+.3f +- %.3f"%v
if A and B: d=[x-y for x,y in zip(A,B)]; k=sum(d)/4; p4=(k,max((sum((x-k)**2 for x in d)/12)**.5,.01))
else: p4=None
print("beside the rule: "+", ".join(f"{k} r {say(r(k))}" for k in ("letters","upper"))); t="pair: "+", ".join(f"{k} {say(v)}" for k,v in P.items())+f"; paris4: AUC {say(p4)}"
if None in P.values() or p4 is None: print("RULE8 END (a figure is missing: read it again first): "+t); sys.exit()
z=sum(min(v/max(e,1e-3),2) for v,e in P.values())/3**.5; q=p4[0]/p4[1]; print("RULE8 %s: %s less %s, %s; z of the pair %+.1f, of paris4 %+.1f"%("GO" if z>=-1 and q>=-1 else "END",n,s,t,z,q))
