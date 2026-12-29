"""mkpool6.py ALL.tsv BUDGET.tsv OUT.tsv PAST.lst ..: a pool that fits a small disk (data/pool6-gb.tsv): of each group (papyrus, kind, scan) whole blocks of ground by lot (1,024 voxels at 2.4 um, 384 else) until its scan chunks reach the GB it may have; blocks with more unseen pieces come first (fresh: those with many pieces, for the chunks they share). Teachers' pieces that CAPM (5) crops have shown go out. OUT.tsv in ALL's form; OUT.tsv.gb: by group what stayed; OUT.tsv.chunks/: a list for fetch.py of all that is needed"""
import sys,os,json,collections,numpy as np
sys.path[:0]=["/root/maxn/tools/ens","/root/maxn/tools/ph2","/root/maxn/tools","/root/arm"]; import pieces; from partchunks import need,per,K; from reserved import table
al,bu,out=sys.argv[1:4]; C=collections.Counter(); CAPM=int(os.environ.get("CAPM","5")); r=np.random.default_rng(6)
for f in sys.argv[4:]: C.update(open(f).read().rstrip("\n").split("\n"))
B={}
for l in open(bu):
    if l[0]!="#" and l.strip(): c=l.rstrip("\n").split("\t"); B[tuple(c[:3])]=(c[3],"fresh" in c[4:])
G=collections.defaultdict(list); capped=0
for l in open(al):
    k,s,_,_,m=l.rstrip("\n").split("\t"); h=k in ("hand","p4","map")
    if not h and C[m]>=CAPM: capped+=1; continue
    w=m.split(); z=w[4]; G[pieces.pap(s),k if h else "mean",z].append(l)
S=collections.defaultdict(set); keep=[]; T=[]; key=lambda g: (g[0],g[1],g[2].split("/")[-2][:14]+"@"+g[2].split("/")[-1]); mm=lambda l: l.rstrip("\n").split("\t")[4]
for g in sorted(G,key=lambda g: (key(g) in B and B[key(g)][0]!="all",g)):
    L=G[g]; b,fresh=B.pop(key(g),("all",False)); z=g[2]
    if fresh: L=[l for l in L if not C[mm(l)]]
    if b=="all": st=L; S[z]|=need(L)
    else:
        q=1024 if float(mm(L[0]).split()[6])<3 else 384; A=collections.defaultdict(list); st=[]; have=set()
        for l in L: w=mm(l).split(); A[tuple(int((float(x)+int(w[3])/2)//q) for x in w[:3])].append(l)
        for a in sorted(A,key=lambda a: r.random()/len(A[a])**2 if fresh else r.random()/(.2+np.mean([C[mm(l)]==0 for l in A[a]]))):
            if len(have)*per(z)/1e9>=float(b): break
            st+=A[a]; have|=need(A[a])
        S[z]|=have
    keep+=st; T.append((*key(g),len(G[g]),len(st),sum(C[mm(l)]==0 for l in st),round(len(need(st))*per(z)/1e9,1) if st else 0))
assert not B,("no such group",B)
open(out,"w").writelines(keep); open(out+".gb","w").writelines("\t".join(map(str,t))+"\n" for t in T); os.makedirs(out+".chunks",exist_ok=True); R=table("/root/arm/reserved.tsv"); tot=0
with open(out+".chunks/list.tsv","w") as g:
    for z,s in S.items():
        if not z.startswith("/root/scans") or not s: continue
        n,lv=z.split("/")[-2:]; u=n[:14]+("" if lv=="0" else "-"+lv); pl=os.path.exists(z+"/.zarray"); top=np.array(json.load(open(z+("/.zarray" if pl else "/zarr.json")))["shape"]); a=np.array(sorted(s),np.int64); a=np.stack([a//K//K,a//K%K,a%K],1); a=a[(a*128<top).all(1)]; np.savetxt(f"{out}.chunks/{u}.chunks",a,"%d"); tot+=len(a)*per(z); g.write(("aws:" if pl else "")+f"{R[n[:14]][0]}/volumes/{n}"+("" if lv=="0" else "@"+lv)+f"\t{os.path.abspath(out)}.chunks/{u}.chunks\n")
V={x for l in keep for x in mm(l).split()[5:8] if x.startswith("/")}
print(len(keep),"pieces of",sum(len(v) for v in G.values())+capped,f"({capped} shown {CAPM} times or more went out),",sum(C[mm(l)]==0 for l in keep),"never shown;",round(tot/1e9,1),"GB of scans;",len(V),"label volumes")
