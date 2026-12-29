"""poolgb.py ALL.tsv PAST.lst ..: by papyrus, kind (hand, p4, map or the teachers' mean) and scan: pieces, how many no crop has shown, how many were shown four times or more, and the GB of scan chunks they need. For a pool that fits a small disk"""
import sys,os,collections,numpy as np
sys.path[:0]=["/root/maxn/tools/ens","/root/maxn/tools/ph2","/root/maxn/tools","/root/arm"]; import pieces; from partchunks import need,per
C=collections.Counter()
for f in sys.argv[2:]: C.update(open(f).read().rstrip("\n").split("\n"))
G=collections.defaultdict(list)
for l in open(sys.argv[1]): k,s,K,I,m=l.rstrip("\n").split("\t"); G[pieces.pap(s),k if k in ("hand","p4","map") else "mean",m.split()[4]].append(m)
S=collections.defaultdict(set)
for (p,k,z),L in sorted(G.items()):
    n=need(L); S[z]|=n; c=[C[m] for m in L]; print(f"{p}\t{k}\t{z.split('/')[-2][:14]}@{z.split('/')[-1]}\t{len(L)}\t{sum(x==0 for x in c)}\t{sum(x>=4 for x in c)}\t{len(n)*per(z)/1e9:.1f}",flush=True)
print("all scans",round(sum(len(v)*per(z) for z,v in S.items())/1e9,1),"GB")
