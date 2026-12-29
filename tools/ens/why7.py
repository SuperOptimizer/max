"""why7.py CONTROL DENSE START: why did the dense run's first part get worse on ground it was never taught? Written 28 December 2026, 21:26 UTC, before the control arm's first step; prints a line that begins with WHY7
DENSE (d0c) lost against START (av807) on scrolls that no net of this line was taught: the hands' labels r -.051 +- .016 (0.5 cm2 in 8 places, a small judge), 0306B by the readers' mean r -.028 +- .011, Paris 4's four held-out boxes AUC -.077. CONTROL (c0) saw the same 3,433 cubes of PHerc1447 and PHerc1667 in the same order and turns from the same start, with the old thin labels and the old loss
Two answers are held against each other, on each of the three judges:
  DIET     two scrolls alone do it, whatever the labels: then CONTROL has lost as much, DENSE less CONTROL is 0
  LABELS   the dense labels or their loss do it: then CONTROL has lost nothing, DENSE less CONTROL is all that DENSE lost
z = (DENSE less CONTROL, less half of what DENSE lost) by the paired error; over 0 speaks for DIET, under 0 for LABELS. The three z's sum by the root of three decides: DIET from +1 on, LABELS from -1 down, between them UNCLEAR
What follows:   DIET: old labels of many scrolls go into every later part (hand labels .20, the ATLAS patches of 19 scrolls .10, some of Paris 4 at 2.4 um)
                LABELS: the same mix, and one short arm parts the two: the same cubes with the dense labels and the OLD loss. Holds it the never-taught ground, the new loss is to blame, else the labels
                UNCLEAR: as DIET, and the arm of LABELS only if a later part falls again"""
import re,sys
c,d,s=sys.argv[1:4]; H="/root/arm/"; rd=lambda f: open(f).read() if __import__("os").path.exists(f) else ""; T="\n".join(rd(f"{H}top/r7-{a}.txt") for a in (c,d))
def pair(k,a,b):   # r of a less b, however the line names them
    m=re.search(rf"^STROKE {k}: {a} less {b} r ([+-][\d.]+) \+- ([\d.]+)",T,re.M); n=re.search(rf"^STROKE {k}: {b} less {a} r ([+-][\d.]+) \+- ([\d.]+)",T,re.M); return (float(m[1]),float(m[2])) if m else (-float(n[1]),float(n[2])) if n else None
def boxes(a):
    m=re.search(rf"^(?:P4H {a}: )?{a}\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)",rd(f"{H}top/e-{a}.txt")+"\n"+rd(f"{H}un/look-{a}.txt"),re.M); return [float(x) for x in m.groups()[1:]] if m else None
Z={}
for k in ("hand","c306"):
    g,f,l=pair(k,d,c),pair(k,d,s),pair(k,c,s)
    if g and f: Z[k]=(g[0]-f[0]/2)/max(g[1],1e-3); print(f"{k}: r, dense less start {f[0]:+.3f} +- {f[1]:.3f}, control less start "+("%+.3f +- %.3f"%l if l else "not read")+f", dense less control {g[0]:+.3f} +- {g[1]:.3f}: z {Z[k]:+.1f}")
A,B,S=boxes(c),boxes(d),boxes(s)
if A and B and S:
    g=[y-x for x,y in zip(A,B)]; m=sum(g)/4; e=max((sum((x-m)**2 for x in g)/12)**.5,.01); f=sum(y-x for x,y in zip(S,B))/4; Z["p4"]=(m-f/2)/e; print(f"p4: AUC, four boxes, dense less start {f:+.3f}, control less start {sum(y-x for x,y in zip(S,A))/4:+.3f}, dense less control {m:+.3f} +- {e:.3f}: z {Z['p4']:+.1f}")
z=sum(Z.values())/len(Z)**.5 if Z else 0; print("WHY7 %s: z %+.1f over %s"%("DIET" if z>=1 else "LABELS" if z<=-1 else "UNCLEAR",z,", ".join(Z) or "nothing"))
