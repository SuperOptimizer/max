"""thinpool.py POOL.tsv RULES.tsv PAST.lst ..: a pool made smaller without its scans or labels at hand (mkpool6.py made it): RULES (data/pool7.tsv): papyrus, kind, scan@level, 0 or fresh (the places no crop of PAST has shown, and all that lie wholly in their chunks); what it does not name stays. Writes POOL.tsv, its .gb and its .chunks/ anew (the old ones: .was); the chunk lists only lose lines, so no scan is needed"""
import sys,os,collections,shutil,numpy as np
H=os.path.dirname(os.path.abspath(__file__)); sys.path[:0]=[H,H+"/..",H+"/../ph2","/root/arm","/root/maxn/tools/ens","/root/maxn/tools/ph2"]; import pieces; from partchunks import need,K
al,rules=sys.argv[1:3]; C=collections.Counter()
for f in sys.argv[3:]: C.update(open(f).read().rstrip("\n").split("\n"))
B={tuple(c[:3]):c[3] for c in (l.rstrip("\n").split("\t") for l in open(rules) if l[0]!="#" and l.strip())}; G=collections.defaultdict(list); W={}
for l in open(al): k,s,_,_,m=l.rstrip("\n").split("\t"); z=m.split()[4]; G[pieces.pap(s),k if k in ("hand","p4","map") else "mean",z.split("/")[-2][:14]+"@"+z.split("/")[-1]].append(l)
old={tuple(c[:3]):float(c[6]) for c in (l.rstrip("\n").split("\t") for l in open(al+".gb"))}; n1=lambda l: need([l]); keep=[]; T=[]; S=collections.defaultdict(set)
for g in sorted(G):
    L=G[g]; b=B.pop(g,"all"); a=need(L); per=old[g]/max(len(a),1); u=lambda l: not C[l.rstrip("\n").split("\t")[4]]
    if b=="0": L=[]
    elif b=="fresh": s=need([l for l in L if u(l)]); L=[l for l in L if n1(l)<=s]
    keep+=L; s=need(L) if L else set(); S[g[2]]|=s; T.append((*g,len(G[g]),len(L),sum(map(u,L)),round(len(s)*per,1)))
assert not B,("no such group",B)
for x in ("",".gb"): os.replace(al+x,al+x+".was")
os.replace(al+".chunks",al+".chunks.was"); os.makedirs(al+".chunks"); open(al,"w",newline="\n").writelines(keep); open(al+".gb","w",newline="\n").writelines("\t".join(map(str,t))+"\n" for t in T); n=0
with open(al+".chunks/list.tsv","w",newline="\n") as f:
    for l in open(al+".chunks.was/list.tsv"):
        v,p=l.rstrip("\n").split("\t"); u=os.path.basename(p)[:-7]; q=u.replace("-","@") if "-" in u else u+"@0"
        if not S.get(q): continue
        a=np.loadtxt(f"{al}.chunks.was/{u}.chunks",np.int64,ndmin=2); a=a[np.isin((a[:,0]*K+a[:,1])*K+a[:,2],np.fromiter(S[q],np.int64))]; n+=len(a); f.write(l); open(f"{al}.chunks/{u}.chunks","w",newline="\n").writelines("%d %d %d\n"%tuple(x) for x in a.tolist())
print(len(keep),"pieces of",sum(map(len,G.values())),",",sum(t[5] for t in T),"never shown;",round(sum(t[6] for t in T),1),"GB of",round(sum(old.values()),1),",",n,"chunks of",len(os.listdir(al+".chunks"))-1,"scans")
