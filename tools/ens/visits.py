"""visits.py ALL.tsv LIST ..: how often has the run been at each hand-labelled place? Crops drawn so far (LISTs: every part of every run whose net this one grew from) by hand set and label volume, beside the pieces the set has. A piece: a window of all.tsv; windows of one label volume overlap, so a place is seen more often than a piece"""
import sys,os,collections
S=collections.Counter()
for f in sys.argv[2:]:
    for l in open(f): S[l.rstrip("\n")]+=1
box=collections.defaultdict(lambda:[0,0,0,0.,0])
for l in open(sys.argv[1]):
    k,s,K,I,m=l.rstrip("\n").split("\t")
    if k not in("hand","p4"): continue
    P=[x for x in m.split() if x.startswith("/")]; b=box[(k,s,os.path.basename(P[-1].rstrip("/")) if P else "?")]; c=S[m]; b[0]+=1; b[1]+=c; b[2]+=c>0; b[3]+=float(K); b[4]=max(b[4],c)
by=collections.defaultdict(list); [by[k[:2]].append((k[2],b)) for k,b in box.items()]; print(len(sys.argv)-2,"lists,",sum(S.values()),"crops")
for (k,s),L in sorted(by.items()): n,c=(sum(b[i] for _,b in L) for i in (0,1)); print("%-4s %-18s label volumes %3d, pieces %6d, crops so far %6d, visits a piece %.2f (most %d), seen %.2f, labelled cells %.3g, crops for 1e6 of them %.1f"%(k,s[:18],len(L),n,c,c/n,max(b[4] for _,b in L),sum(b[2] for _,b in L)/n,sum(b[3] for _,b in L),1e6*c/max(1,sum(b[3] for _,b in L))))
for l,b in sorted(by[("p4","PHercParis4")] or [x for k,v in by.items() if k[0]=="p4" for x in v]): print("  ",l[:80],"pieces %d crops %d visits a piece %.2f"%(b[0],b[1],b[1]/b[0]))
