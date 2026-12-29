"""mapshare.py DIR PIECES.tsv SHARE FROM TO OUTDIR [SEED 1]: the parts big-FROM..TO.lst of a run with Paris 4's 3D map in SHARE of their crops, in place of crops of the teachers' mean drawn by lot; hands and all other lines keep their places, so do length and order.
The map's pieces are such as no part of the run has (a piece comes once), spread evenly over the scan; inside a part they go by z, as every scan's do. big-NN.cm2 is put right. Prints the kinds before and after"""
import sys,re,collections,numpy as np
D,P,S,A,B,O=sys.argv[1],sys.argv[2],float(sys.argv[3]),int(sys.argv[4]),int(sys.argv[5]),sys.argv[6]; r=np.random.default_rng(int((sys.argv+["1"])[7]) if len(sys.argv)>7 else 1); f=lambda d,k: f"{d}/big-{k:02d}.lst"
K=collections.defaultdict(list); cells={}; per=eval(re.search(r"labelled face: (\{.*?\})",open(D+"/long.log").read())[1]); up=0.   # (longlist.py's cells to a cm2, for big-NN.cm2)
for l in open(P): t=l.rstrip("\n").split("\t"); K[t[0]].append(t[4]); cells[t[4]]=float(t[2]) or 60000
mean,mapp=set(K["mean"]),K["map"]; import glob
used={l.rstrip("\n") for g in glob.glob(D+"/big-??.lst") for l in open(g)}; free=[m for m in mapp if m not in used]; free=[free[i] for i in r.permutation(len(free))]; kind=lambda l: "map" if l in M else "teachers" if l in mean else "paris 4 hand" if "p4-gp25" in l else "hand"; M=set(mapp)
for k in range(A,B+1):
    L=[l.rstrip("\n") for l in open(f(D,k))]; n0=collections.Counter(map(kind,L)); q=max(round(S*len(L))-n0["map"],0); w=np.array([i for i,l in enumerate(L) if l in mean]); w=np.sort(r.choice(w,q,replace=False))
    if q>len(free): raise SystemExit("the map has too few pieces left")
    N=sorted(free[:q],key=lambda m:int(m.split()[0])); free=free[q:]; o=int(r.integers(q)) if q else 0
    for i,j in enumerate(w): m=N[(i+o)%q]; up+=cells[m]/per["map"]-cells[L[j]]/per["mean"]; L[j]=m
    open(f(O,k)[:-3]+"cm2","w").write("%.0f\n"%(float(open(f(D,k)[:-3]+"cm2").read())+up))
    open(f(O,k),"w").writelines(l+"\n" for l in L); n1=collections.Counter(map(kind,L)); print("part %02d"%k,len(L),"crops;"," ".join("%s %.3f->%.3f"%(x,n0[x]/len(L),n1[x]/len(L)) for x in sorted(n0|n1)))
print(len(free),"pieces of the map left")
