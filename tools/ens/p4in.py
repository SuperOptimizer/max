"""p4in.py PART.lst ALL.tsv ATHAND.tsv OUT.lst N CAP LIST ..: PHercParis4's hand labels back to N crops of a part that is drawn already, inside the hand labels' share: other hand crops give up their places, first those whose piece has been seen CAP times (LISTs: every part before this one), then by lot, each set in proportion. In come the Paris 4 pieces least seen, of those whose chunks lie on the disk (ATHAND: athand.py's list). Everything else keeps its place, so no new chunk is needed"""
import sys,collections,numpy as np
part,al,hand,out,N,cap=sys.argv[1:7]; N,cap=int(N),int(cap); S=collections.Counter(l.rstrip("\n") for f in sys.argv[7:] for l in open(f)); r=np.random.default_rng(404)
rd=lambda f:[l.rstrip("\n").split("\t") for l in open(f)]; H={t[4]:t[1] for t in rd(al) if t[0]=="hand"}; P4={t[4] for t in rd(al) if t[0]=="p4"}; Q=[t[4] for t in rd(hand) if t[0]=="p4"]
L=[l.rstrip("\n") for l in open(part)]; h=[i for i,m in enumerate(L) if m in H]; p=[i for i,m in enumerate(L) if m in P4]; n=N-len(p); now=set(L); C=collections.Counter()
over=[]
for i in h: C[L[i]]+=1; S[L[i]]+C[L[i]]>cap and over.append(i)
over=over[:n]; o=set(over); rest=[i for i in h if i not in o]; go=over+[rest[j] for j in r.permutation(len(rest))[:n-len(over)]]; new=sorted((m for m in Q if m not in now),key=lambda m:(S[m],r.random()))[:n]; assert len(new)==n,(len(new),n)
b=collections.Counter(H[L[i]] for i in h); g=collections.Counter(H[L[i]] for i in go)
for i,m in zip([go[j] for j in r.permutation(n)],new): L[i]=m
open(out,"w").writelines(m+"\n" for m in L); print("Paris 4 %d -> %d of %d crops, other hand %d -> %d; over %d visits: %d; the new ones seen before: %s"%(len(p),N,len(L),len(h),len(h)-n,cap,len(over),dict(collections.Counter(S[m] for m in new)))); print("given up by set:",{k:"%d of %d"%(g[k],b[k]) for k in sorted(b)})
