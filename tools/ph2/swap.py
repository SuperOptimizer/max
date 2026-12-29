"""swap.py WIN.tsv NEW.tsv OUT.tsv FROM[,FROM..] [AFTER]: windows of NEW (windows.py, a CONF of the new items alone) in the places of as many windows of the items FROM, drawn at random and seeded; the order of all others stays.
AFTER: only places after that step are given away (the run goes on from a save of that step). At most a tenth of the list, and never over half of what an item of FROM has left: else refused"""
import sys,collections,numpy as np
W,N=[open(f).read().splitlines() for f in sys.argv[1:3]]; F=sys.argv[4].split(","); a=int(sys.argv[5]) if len(sys.argv)>5 else 0; r=np.random.default_rng(7); it=lambda l: l.split("\t")[0]
P={f:[i for i,l in enumerate(W) if i>=a and it(l)==f] for f in F}; tot=sum(map(len,P.values())); new=set(map(it,N)); assert N and all(P.values()) and not new&set(map(it,W)),"no such item, or the new one is there already"
if len(N)>len(W)//10 or len(N)>tot//2: raise SystemExit(f"swap: {len(N)} new windows; at most {min(len(W)//10,tot//2)}")
at=r.permutation(np.concatenate([P[f] for f in F]))[:len(N)]
for i,l in zip(at,N): W[i]=l
open(sys.argv[3],"w",newline="\n").write("\n".join(W)+"\n"); print(len(W),"windows;",dict(collections.Counter(map(it,W))))
