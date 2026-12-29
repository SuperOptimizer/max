"""longlist.py OUT.lst PIECES.tsv CROPS [SEED 43]: the long run's crops of 512^3 out of cover.py's pieces, counted in labelled cm2.
By papyrus (every label of it together) as the root of its labelled face, none over TOP (.25) of the run; inside a papyrus the kinds as KINDS (hand .40, map .10, p4 .10, mean .40, those it has); a piece comes at most VISITS times (hand 4, p4 3, map 1, mean 2); what a ceiling holds back goes to the others.
ROWS: names of boxes (commas between) whose teachers' maps show rows of writing: a kind of their own, at most 3 visits.
ROWL: a file of crops (their lines) that lie in columns of writing: the same kind "rows". SHARE: papyrus=share of the run,.. for some, whatever their face; the others part the rest as above.
PAST: lists of runs before this one (commas between): the pieces they hold come after those that no run has seen, and FRESH is counted.
Of the teachers' pieces half have INK (.05) of ink or more (the soft dice needs some to hold on to). OUT.tsv: papyrus, kind, pieces, crops, cm2. The labelled face of a cell count: cells per cm2 are measured on some pieces of each kind (exposed faces of the known cells / 3, Crofton's count for sheets of any slope)"""
import sys,os,re,collections,numpy as np
sys.path[:0]=[os.path.dirname(os.path.abspath(__file__)),os.path.dirname(os.path.abspath(__file__))+"/../ph2","/root/ph2"]
import pieces
E=os.environ.get; TOP,INK=float(E("TOP",".25")),float(E("INK",".05")); f=lambda s: dict((k,float(v)) for k,v in (x.split("=") for x in s.split(","))); SH=f(E("KINDS","hand=.40,map=.10,p4=.10,mean=.40,rows=.40")); VI=f(E("VISITS","hand=4,p4=3,map=1,mean=2,rows=3")); MAPK=60000; ROWS=[b for b in E("ROWS","").split(",") if b]; ROWL=set(open(E("ROWL")).read().split("\n"))-{""} if E("ROWL") else set(); FIX=f(E("SHARE")) if E("SHARE") else {}
vi=lambda p,k: VI.get(p+":"+k,VI[k])   # (VISITS may name a papyrus: 1667c:mean=1)
PAST=collections.Counter(l.rstrip("\n") for f in E("PAST","").split(",") if f for l in open(f))   # (a crop is known again by its line: the same volume is cut into the same crops)
pap=pieces.pap
def area(l):   # known cells and cm2 of one piece's own block
    from handens import look
    t=l.split(); d=int(t[3]); um=float(t[6]); A=np.array(t[8:20],float).reshape(3,4); e=9.6/um; c=(d-1)/2+e*(np.arange(128)-63.5); g=np.stack(np.meshgrid(c,c,c,indexing="ij"),-1)+np.array(t[:3],int); x=look(t[7],g,A).reshape((128,)*3); k=(x>0)&(x!=2); return k.sum(),sum(int((np.diff(k.astype(np.int8),axis=a)!=0).sum()) for a in range(3))/3*(9.6e-4)**2
def fill(want,room):   # shares that a ceiling cuts are given to the others
    w=np.array(want,float); r=np.array(room,float); x=np.zeros(len(w)); left=w.sum(); live=w>0
    for _ in range(60):
        if left<1e-9 or not live.any(): break
        a=np.where(live,w,0); a=a/a.sum()*left; y=np.minimum(x+a,r); left-=(y-x).sum(); x=y; live&=x<r-1e-9
    return x
if __name__=="__main__":
    out,src=sys.argv[1:3]; N=int(sys.argv[3]); r=np.random.default_rng(int((sys.argv+["43"])[4]) if len(sys.argv)>4 else 43); G=collections.defaultdict(lambda: collections.defaultdict(list))
    for l in open(src): k,s,K,I,m=l.rstrip("\n").split("\t"); k="rows" if k=="mean" and (m in ROWL or any(b in m for b in ROWS)) else k; G["p4" if k=="map" else pap(s)][k].append((float(K) or MAPK,float(I),m))
    P=sorted(G); per={}
    for k in SH:
        S=[x[2] for p in P for x in G[p].get(k,[])] if k!="map" else []; q=[area(S[i]) for i in r.permutation(len(S))[:48]] if S else []; q=[x for x in q if x[0]>4000]; per[k]=sum(x[0] for x in q)/sum(x[1] for x in q) if q else 0
    per["map"]=per["p4"]; print("cells of 9.6 um to a cm2 of labelled face:",{k:round(v) for k,v in per.items()},"(one layer: 1085069)")
    room=[min(TOP*N,sum(vi(p,k)*len(v) for k,v in G[p].items())) for p in P]; want=[sum(sum(x[0] for x in v)/max(per[k],1) for k,v in G[p].items())**.5 for p in P]; fx=np.array([FIX.get(p,0) for p in P]); assert all(k in P for k in FIX),(FIX,P); want=np.where(fx>0,0,want); n=np.where(fx>0,np.minimum(fx*N,[sum(vi(p,k)*len(v) for k,v in G[p].items()) for p in P]),0); n=n+fill(want/sum(want)*(N-n.sum()),np.where(fx>0,0,room)); L=[]; T=[]
    for p,c in zip(P,n):
        ks=list(G[p]); w=np.array([SH[k] for k in ks]); m=fill(w/w.sum()*c,[vi(p,k)*len(G[p][k]) for k in ks])
        for k,q in zip(ks,m):
            V=G[p][k]; q=int(round(q)); a=[i for i,x in enumerate(V) if x[1]>=INK*x[0]]; b=[i for i,x in enumerate(V) if x[1]<INK*x[0]]
            def draw(S,q): return [S[i] for _ in range(q//len(S)+1) for i in np.lexsort((-np.log(r.random(len(S)))/np.array([V[j][0] for j in S]),[PAST[V[j][2]] for j in S]))][:q] if S and q>0 else []   # (what does not come this time is drawn by lot with its labelled face as weight)
            if k in ("mean","rows"): h=int(min(max(q/2,q-vi(p,k)*len(b)),vi(p,k)*len(a))); o=draw(a,h)+draw(b,q-h)
            else: o=draw(list(range(len(V))),q)
            if not o: continue
            o=[o[i] for i in r.permutation(len(o))]; L+=[((j+r.random())/len(o),V[i][2]) for j,i in enumerate(o)]; cm=sum(V[i][0] for i in o)/max(per[k],1); ik=sum(V[i][1] for i in o)/max(sum(V[i][0] for i in o),1); T.append((p,k,len(V),len(o),cm,ik,len(a)/len(V)))
    # the order, as big.py's: the pieces of one scan go by z from a place drawn by lot, a little shuffled, every scan's spread evenly over the run, a second visit half a run later or more: so a stretch holds all papyri and a scan's chunks are needed for a time only
    Z=collections.defaultdict(list); C=collections.Counter()
    for _,m in L: t=m.split(); q=C[m]; C[m]+=1; Z[t[4],q].append((int(t[0])+int(t[3])*2*r.uniform(-1,1),m))
    off={ct:r.random() for ct,_ in Z}; L=[]
    for (ct,q),X in Z.items(): X.sort(); nv=sum(1 for c,_ in Z if c==ct); L+=[(((j+r.random())/len(X)+off[ct]+q/nv)%1,m) for j,(_,m) in enumerate(X)]
    L.sort(); L=L[:len(L)//8*8]; open(out,"w").writelines(m+"\n" for _,m in L); open(out[:-4]+".tsv","w").writelines("%s\t%s\t%d\t%d\t%.1f\t%.3f\t%.3f\n"%x for x in T)
    print("papyrus      kind   pieces   crops  visits     cm2   ink of the face, pieces with 5 %")
    for p,k,a,b,c,i,j in sorted(T,key=lambda x:-x[3]): print("%-12s %-5s %7d %7d   %4.1f %8.1f   %.3f %.2f"%(p[:12],k,a,b,b/a,c,i,j))
    for k in SH: x=[t for t in T if t[1]==k]; print("%-5s %d pieces, %d crops (%.2f), %.0f cm2"%(k,sum(t[2] for t in x),sum(t[3] for t in x),sum(t[3] for t in x)/max(len(L),1),sum(t[4] for t in x)))
    PART=int(E("PART","38400")); n=max(1,round(len(L)/PART)); [open("%s-%02d.lst"%(out[:-4],i),"w").writelines(m+"\n" for _,m in (L[i*PART:(i+1)*PART] if i<n-1 else L[i*PART:])) for i in range(n)]; print(n,"parts")
    cm={}
    for p in P:
        for k,V in G[p].items():
            for x in V: cm[x[2]]=x[0]/max(per[k],1)
    c=np.cumsum([cm[m] for _,m in L]); [open("%s-%02d.cm2"%(out[:-4],i),"w").write("%.0f\n"%c[(i+1)*PART-1 if i<n-1 else -1]) for i in range(n)]
    if PAST: u={m for _,m in L if not PAST[m]}; print("FRESH: %.0f cm2 that no run before had seen, in %d crops"%(sum(cm[m] for m in u),sum(m in u for _,m in L)))
    print(len(L),"crops of",N,"; %.0f cm2 of labelled face seen, %.0f cm2 there is; LONGDONE"%(sum(t[4] for t in T),sum(sum(x[0] for x in v)/max(per[k],1) for p in P for k,v in G[p].items())))
