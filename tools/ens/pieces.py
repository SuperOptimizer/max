"""pieces.py: crops of 512^3 voxels of 2.4 um round the labelled face, cut from windows of 1024^3, of what lies on disk (the trials SMALL and FIT, docs/ink3d.md)
  make OUT.tsv LIST..        every window of the lists (one that comes twice counts once) -> up to 4 pieces that do not overlap, each over MIN known cells of a face (9.6 um) and with all its chunks on disk: kind, set, known, ink over .5, the block's line. Windows with Paris 4's map alone: their eighths
  other OUT.lst FIXED.lst PIECES.tsv N   N pieces of the same sets as FIXED's, over 5 mm from every one of them, the most face first
  mix OUT.lst PIECES.tsv STEPS [SEED]    a list of STEPS crops, each set's in turn: hands .5, Paris 4 .25 (its map .15, hand labels .10), teachers' means the rest; inside a kind by papyrus as the root of what it has; a piece comes again only when its papyrus' pieces are through"""
import sys,os,re,glob,collections,numpy as np
from concurrent.futures import ProcessPoolExecutor
sys.path[:0]=[os.path.dirname(os.path.abspath(__file__)),os.path.dirname(os.path.abspath(__file__))+"/../ph2"]
from fitlist import eighth
S="/root/scans"; DONE={}; MIN=12000
def have(l):   # are the chunks of the block (and 32 voxels round it) here?
    w=l.split(); p=w[4]
    if not p.startswith(S): return os.path.exists(p)
    n,lv=p.split("/")[-2:]; f=f"{S}/{n}.done" if lv=="0" else f"{S}/{n}.{lv}.done"
    if f not in DONE: DONE[f]=set(map(tuple,np.loadtxt(f,int,ndmin=2).tolist())) if os.path.exists(f) else set()
    if (f,"sh") not in DONE:
        import json; J=p+("/.zarray" if os.path.exists(p+"/.zarray") else "/zarr.json"); DONE[(f,"sh")]=json.load(open(J))["shape"] if os.path.exists(J) else None
    H,sh=DONE[f],DONE[(f,"sh")]
    if not H or sh is None: return False
    o=np.array(w[:3],int); d=int(w[3]); a=np.maximum(o-32,0)//128; e=(o+d+31)//128
    return all((z,y,x) in H for z in range(a[0],e[0]+1) for y in range(a[1],e[1]+1) for x in range(a[2],e[2]+1) if z*128<sh[0] and y*128<sh[1] and x*128<sh[2])
def kind(t):
    if len(t)<20: return "map"
    n=os.path.basename(t[7]); return "p4" if "p4-gp25" in n else "mean" if "/ens-" in t[7] or n.startswith("atlas") or re.search(r"-z\d+-y\d+-x\d+",n) else "hand"   # (a name with -z.-y.-x. is a box of a scroll, labelled by the teachers elsewhere)
def cut(l):
    t=l.split(); k=kind(t); out=[]
    if k=="map":   # (eight places of a window of 1104 on a 2.4 um scan; the block of a crop of 512: 640)
        o=np.array(t[:3],int); d=int(t[3]); need=int(np.ceil(512*np.exp(.06)+23)//16*16)+64
        for i in range(8): q=o+np.array([(i>>2)&1,(i>>1)&1,i&1])*(d-need); m=" ".join([*map(str,q),str(need),*t[4:]]); have(m) and out.append((k,"p4map",0,0,m))
        return out
    fine=float(t[6])<3
    for K,I,_,m in eighth(l,512,4,.06):
        if K>=MIN and have(m): out.append((k,os.path.basename(t[7]),K,I,m))
    return out
def pap(s):
    import re; m=re.search(r"0172|p172|0139c|0139|0814c|0826c|0191c|0813c|1203c|0257c|1545c|0125c|0800c|0268c|p139|1667c|1667|0009b|p9b|0814|p814|0841|0846a|0846b|0500p2|1447|0211|0125|0800|0813|0343p|frag\d|manb|man5|1756p|1592p|1585p|1482p|0525|cass94|hercparis3|p4",s.lower()); g=m[0] if m else re.sub(r"^(all|ens|atlas)-","",re.sub(r"\.zarr$","",s.lower())); g=re.sub(r"^pherc(?=\d)","",re.sub(r"-z\d+-y\d+-x\d+$","",g))
    return {"p172":"0172","p139":"0139","p9b":"0009b","p814":"0814"}.get(g,g)
if __name__=="__main__":
    c,out=sys.argv[1:3]
    if c=="make":
        L=list(dict.fromkeys(l.strip() for f in sys.argv[3:] for l in open(f) if len(l.split()) in (8,20))); print(len(L),"windows"); n=collections.Counter()
        with ProcessPoolExecutor(int(os.environ.get("JOBS","26"))) as P,open(out+".t","w") as f:
            for r in P.map(cut,L,chunksize=8):
                for x in r: f.write("\t".join(map(str,x))+"\n"); n[x[0]]+=1
        os.replace(out+".t",out); print("pieces",dict(n))
    elif c=="other":
        F=[l.split() for l in open(sys.argv[3])]; R=[l.rstrip("\n").split("\t") for l in open(sys.argv[4])]; N=int(sys.argv[5]); C=collections.defaultdict(list); W=collections.Counter(os.path.basename(t[7]) for t in F); ce=lambda t: (np.array(t[:3],float)+float(t[3])/2)*float(t[6])
        for t in F: C[t[4]].append(ce(t))
        G=collections.defaultdict(list)
        for k,s,K,I,m in R:
            t=m.split()
            if s in W and int(I)>=400 and int(K)-int(I)>=400 and all(np.abs(ce(t)-x).max()>5000+1230 for x in C[t[4]]): G[s].append((int(K),m))
        with open(out,"w") as f:
            for s,w in W.items(): o=sorted(G[s],reverse=True)[:round(w*N/len(F))]; f.writelines(m+"\n" for _,m in o); print(s,w,"fixed,",len(o),"others of",len(G[s]))
    else:
        T=int(sys.argv[4]); r=np.random.default_rng(int(sys.argv[5]) if len(sys.argv)>5 else 43); G=collections.defaultdict(lambda: collections.defaultdict(list)); A=collections.Counter(); Q=collections.defaultdict(list); far=[]; seen=[]; CAP=8; seenl=set()
        for l in (x for f in sys.argv[3].split(",") for x in open(f)):
            k,s_,K,I,m=l.rstrip("\n").split("\t")
            if "/root/lab/p3/" in m:   # (Paris 3: the stretched copy, or none)
                m=m.replace("/root/lab/p3/","/root/lab/s/p3/")
                if not os.path.exists(m.split()[7]+".txt"): continue
            if m not in seenl: seenl.add(m); Q[k,s_,m.split()[4]].append((m,int(K),int(I)))
        for (k,s_,ct),v in sorted(Q.items()):   # a slab of each larger set stays out: what lies within 2.5 mm of it is not used
            if k!="map" and len(v)>=60:
                um=float(v[0][0].split()[6]); z=np.array([(float(m.split()[0])+float(m.split()[3])/2)*um for m,_,_ in v]); a=r.uniform(.05,.85); lo,hi=np.quantile(z,[a,a+.08]); hi=max(hi,lo+1500); inn=(z>=lo)&(z<=hi); near=(z>lo-3800)&(z<hi+3800)
                f=[v[i] for i in np.flatnonzero(inn) if v[i][2]>=400 and v[i][1]-v[i][2]>=400]
                if len(f)>=4 and near.mean()<.4: far+=[(s_,x[0]) for x in sorted(f,key=lambda x:-x[1])[:10]]; v=[v[i] for i in np.flatnonzero(~near)]; w=[x for x in v if x[2]>=400 and x[1]-x[2]>=400]; seen+=[(s_,w[i][0]) for i in r.permutation(len(w))[:10]]
            for m,K,I in v: G[k][pap(s_)].append((m,K))
        SH={"hand":.5,"map":.15,"p4":.10,"mean":.25}; E=[]
        for k,V in G.items():
            n=np.array([len(v)**.5 for v in V.values()]); c=np.array([CAP*len(v)/(SH[k]*T) for v in V.values()]); c=np.minimum(c,.2) if len(n)>5 else c; w=np.zeros(len(n))
            for _ in range(50): fr=w<c-1e-12; w=np.where(fr,np.minimum(w+(1-w.sum())*n*fr/max((n*fr).sum(),1e-9),c),w)
            for (p,v),q in zip(V.items(),w):
                m=int(round(SH[k]*T*q)); o=[i for _ in range(m//len(v)+1) for i in r.permutation(len(v))][:m]; E+=[((j+r.random())/m,v[i][0]) for j,i in enumerate(o)]; A[k]+=sum(v[i][1] for i in o); print(f"  {k:5s} {p:12s} {len(v):6d} pieces, {m:5d} crops, {m/len(v):.1f} visits each")
        E.sort(); n0=len(E); E=[E[i%len(E)] for i in range(T)]; open(out,"w").writelines(m+"\n" for _,m in E); [open(out[:-4]+x+".lst","w").writelines(m+"\n" for _,m in y) for x,y in (("-far",far),("-seen",seen))]
        print(T,"crops,",n0,"drawn; known cells of a face a crop:",{k:round(a/(SH[k]*T)) for k,a in A.items()},"; left out for the score",len(far),"of",len({x for x,_ in far}),"sets, as many seen",len(seen))
