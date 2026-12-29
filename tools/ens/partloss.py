"""partloss.py bigrun.log: the loss by kind of crop, the mean of each part, its best constant and how far it stands under it"""
import sys,re
T=open(sys.argv[1]).read().splitlines(); P={}; p=None
for l in T:
    m=re.search(r'PART (\d\d) step',l)
    if m: p=m[1]
    m=re.match(r'(\S.*?)\s{2,}(\d+)\s+(\S+) \((\S+)\)\s+([\d. ]+)$',l)
    if m and p: P.setdefault(p,{})[m[1]]=(int(m[2]),float(m[3]),[float(x) for x in m[5].split()])
ks=sorted(P); print(ks)
for k in P[ks[-1]]:
    r=[]
    for q in ks:
        if k in P[q]: n,c,v=P[q][k]; a=sum(v)/len(v); r.append('%.3f (%.2f, under it %.3f)'%(a,c,c-a))
    print('%-16s'%k,' | '.join(r))
