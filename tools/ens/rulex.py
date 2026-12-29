"""rulex.py ARM CONTROL START: is what the dense labels broke mended in a short arm? 28 December, 23:05 UTC, fixed before the arm's first step; the control (old thin labels, old loss, the very same 3,433 cubes) stood at Paris 4's AUC .848, its blank over .5 13.4 %, the pair's r .478, the pair's ink at 5 % of blank .432
  p4 AUC      no more than .010 under the control's
  p4 blank    over .5: at most 15 %
  pair r      (hand labels of 0306B and 0343, paired) no more than .017 under the control's
  pair ink    found at 5 % of blank, no more than .027 under the control's
All four: MENDED, the mixed part starts with this loss. Two or three with p4's AUC among them: MENDED IN PART, the mixed part all the same, and the bound that failed is named. Else NOT MENDED: the next arm
  depth       x2 alone (its name begins so), fixed 23:10 UTC before it began: on Paris 4 (profile4.py) the ink's share over .5 is largest at +1 or +2 voxels again, and blank over .5 at -3 to 0 no more than 1.5 times the control's. For other arms the line stands beside the rule"""
import re,sys
n,c,s=sys.argv[1:4]; H="/root/arm/"; rd=lambda f: open(f).read() if __import__("os").path.exists(f) else ""
def p4(a): m=re.search(rf"^P4H {a}: \S+\s+([\d.]+)\s+[\d.]+\s+[\d.]+\s+[\d.]+\s+[\d.]+\s+([\d.]+)\s+([\d.]+)",rd(f"{H}top/e-{a}.txt"),re.M); return [float(x) for x in m.groups()] if m else None
A,B=p4(n),p4(c); m=re.search(rf"^STROKE hand: {n} less {c} r ([+-][\d.]+) \+- ([\d.]+).*ink at 5 % ([+-][\d.]+) \+- ([\d.]+)",rd(f"{H}top/r7-{n}.txt"),re.M)
if not (A and B and m): print("RULEX %s: figures are missing (p4 %s, control's %s, pair %s)"%(n,A,B,bool(m))); sys.exit(1)
g=[float(x) for x in m.groups()]; T=[("p4 AUC",A[0]>=B[0]-.0101,"%.3f against %.3f"%(A[0],B[0])),("p4 blank over .5",A[2]<=15,"%.1f %% against %.1f, ink over .5 %.1f against %.1f"%(A[2],B[2],A[1],B[1])),("pair r",g[0]>=-.0171,"%+.3f +- %.3f"%tuple(g[:2])),("pair ink at 5 %",g[2]>=-.0271,"%+.3f +- %.3f"%tuple(g[2:]))]
for k,o,t in T: print(f"RULEX {n} {k}: {t}: {'held' if o else 'FAILED'}")
e=rd(f"{H}top/e-{n}.txt"); m=re.search(rf"^PROFILE4 {n}\s+ink\s+([\d. ]+?)\s+[+-][\d.]+$",e,re.M); d=re.search(rf"^DEEP4 {n}\s.*?([\d.]+) times {c}",e,re.M); five=n.startswith("x2")
if m and d: v=[float(x) for x in m[1].split()]; p=v.index(max(v))-6; o=p in (1,2) and float(d[1])<=1.5; t="ink's peak at %+d, blank inside the sheet %s times the control's"%(p,d[1]); print(f"RULEX {n} depth: {t}: {'held' if o else 'FAILED'}{'' if five else ' (beside the rule)'}"); T+=[("depth",o,t)] if five else []
elif five: print(f"RULEX {n}: no depth profile"); sys.exit(1)
k=sum(o for _,o,_ in T); print("RULEX %s: %s, %d of %d"%(n,"MENDED" if k==len(T) else "MENDED IN PART" if k>1 and T[0][1] else "NOT MENDED",k,len(T)))
