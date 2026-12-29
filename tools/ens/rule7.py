"""rule7.py CONTROL DENSE: the rule for the first look of the pass over whole volumes, written on 28 December 2026 before its first step; reads top/r7-DENSE.txt and r7-CONTROL.txt (look7.sh), prints a line that begins with RULE7
Two arms from the same start (av8-07, the long run's mean at 300,000 crops, itself from random weights): the same cubes of 1024^3 in the same order and turns, the first 3,750 of the pass; CONTROL on the strips' thin labels with the loss of the long run, DENSE on the whole volumes with --solid
What is compared: r of the net's map with the target, after both have lost what is broader than 1.75 mm (strokejudge.py), DENSE less CONTROL, with the paired error. Judges, all on ground that no list holds:
  hand     the hand labels of PHerc0306B and 0343 together, scrolls never taught at all: no net made them, so they favour neither arm. Weight 2
  letters  PHerc1447's held-out letters. Weight 1
  upper    PHerc0139's upper third. Weight 1
The target of letters and upper is the mean of V3, V4 and Studio on the painted face, made as the control's labels were: if they favour an arm, then the control. That is why they weigh half
STOP if hand is lower by two of its errors or more, or if the weighted mean of the three is lower by two of its errors or more. Else GO, also when nothing can be told apart: dense labels were decided on, and 3,750 cubes are a twentieth of the pass. A judge that is missing: LOOK, the run waits for nobody and goes on, and it is said"""
import re,sys
c,d=sys.argv[1:3]; W={"hand":2,"letters":1,"upper":1}; T=""; D={}
for a in (c,d):   # (the net looked at later is held against the earlier one: either way round)
    try: T+=open(f"/root/arm/top/r7-{a}.txt").read()+"\n"
    except OSError: pass
for k in W:
    m=re.search(rf"^STROKE {k}: {d} less {c} r ([+-][\d.]+) \+- ([\d.]+)",T,re.M)
    b=re.search(rf"^STROKE {k}: {c} less {d} r ([+-][\d.]+) \+- ([\d.]+)",T,re.M)
    if m or b: D[k]=(float(m[1]),float(m[2])) if m else (-float(b[1]),float(b[2]))
s=", ".join("%s %+.3f +- %.3f"%(k,*v) for k,v in D.items())
if len(D)<3: print("RULE7 LOOK:",", ".join(k for k in W if k not in D),"not read;",s or "nothing read","; goes on"); sys.exit()
n=sum(W.values()); m=sum(W[k]*D[k][0] for k in W)/n; e=sum((W[k]*D[k][1])**2 for k in W)**.5/n; bad=D["hand"][0]<=-2*D["hand"][1] or m<=-2*e
print("RULE7 %s: dense less control: %s; weighted mean %+.3f +- %.3f"%("STOP" if bad else "GO",s,m,e))
