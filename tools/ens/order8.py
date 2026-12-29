"""order8.py IN.lst OUT.lst [N 8]: the same crops, their order changed a little: every N in a row from different papyri (Paris 4's map and its hand labels count as two; a second of one papyrus only when its oldest crop waits over 200 places), for first24 --every N"""
import sys,os,collections
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); from pieces import pap
def of(l): t=l.split(); return "map" if len(t)<20 else pap(os.path.basename(t[7]))
L=open(sys.argv[1]).read().split("\n")[:-1]; N=int((sys.argv+["8"])[3]) if len(sys.argv)>3 else 8; Q=collections.defaultdict(collections.deque)
for i,l in enumerate(L): Q[of(l)].append(i)
out=[]; tw=0; mx=0
while len(out)<len(L):
    G=collections.Counter()
    while sum(G.values())<N and len(out)<len(L):
        c=[(q[0],k) for k,q in Q.items() if q and (G[k]==0 or len(out)-q[0]>200)]
        if not c: c=[(q[0],k) for k,q in Q.items() if q]
        i,k=min(c); Q[k].popleft(); tw+=G[k]>0; G[k]+=1; mx=max(mx,abs(len(out)-i)); out.append(i)
open(sys.argv[2],"w").write("".join(L[i]+"\n" for i in out)); print(len(out),"crops; a papyrus twice in a step",tw,"times; a crop moved by",mx,"places at most")
