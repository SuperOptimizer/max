"""passes.py count VOLUME.zarr OUT.npz    a scroll's dense label volume (0 unknown, 1 blank papyrus, 2 air and voids, else ink (v - 1) / 254; the scan's own grid, chunks of 128^3) counted in blocks of 16^3: known papyrus, ink over half, air
passes.py plan SPEC.tsv OUT [FROM 0]    one pass over whole volumes (28 December 2026), as EIGHTHS (8) lists for first24: OUT/part-KK.lst, a fixed place a line, read in this order. Lists before FROM stay as they are (they are trained)
SPEC, a scroll a line: NAME, SCAN/LEVEL, um, VOLUME.zarr, OUT.npz, FIRST: the eighth it joins at, and, if named, the SHARE of its cubes that is taken (1), every so manieth, and then FINE,UM,SHARE,FROM: from eighth FROM on this SHARE of its cubes is read from the scan's array FINE, whose voxel UM is a whole part of um (the same places, the labels through a matrix; the cube's box is 1104 voxels wide at 2.4 um). Cubes of P (1024) voxels of 2.4 um side by side over the known part, each once; the grid's own place is drawn for every scroll and PASS (0, 1, ..; the trainer turns each cube one of 16 ways by lot). Left out: cubes with under MINP (.02) of the known papyrus that the median cube holds, and those within 2.5 mm of a box of HOLD (near.py's rule, the trainer's own), and those that end over a bar of BARS (reserved.tsv,judge-thirds.tsv; a scan that neither names is refused)
The cubes of a scroll are walked through along z, row by row, at FRONTS (6) places of it at once, all evenly from its first eighth to the end, and the scrolls mixed: every eighth holds all scrolls and six regions of each, a chunk is wanted by neighbours that come soon after each other, so that a small disk holds what is read ahead (feed.py), and a scroll that joins later moves no other scroll's cube. A line "NAME SHARE" in front.tsv beside SPEC: that share of a scroll that is there from the start goes into eighth 0 (else an eighth of it), so that the control arm gets its windows while other scrolls are still on their way. SPEC lines "@LIST SHARE": windows of hand labels (handwin.py), so that SHARE of every eighth is theirs, taken in the list's order, begun again at its end
A file MIX beside SPEC, "N [CAP .25]": eighth FROM is to hold N cubes of dense volumes, evenly from all scrolls that stand, no scroll over CAP of them, and the scroll drawn by lot for every window (28 December: with its fixed rate the net leaned to the scroll it had seen last); each scroll goes on along its own six walks, so chunks stay as cheap; what is left lies evenly over the eighths after it
passes.py solid SPEC.tsv PLAN.txt    from what plan printed: N0,K,W for first24 --solid, N0 the papyrus of a middling cube and K its ink over half in cells of 9.6 um (over all cubes), W 4
A line a list: cubes, ink's share, ground (the papyrus' volume over SHEET, 160 um: for the eye only). OUT/scan-NN.chunks and scan.tsv for fetch.py: all chunks that the lists from FROM on read, of the scans that REMOTE names (PHERC/volumes/NAME.zarr[@LEVEL] a line)"""
import sys,os,glob,json,time,numpy as np
from concurrent.futures import ProcessPoolExecutor
B=16; C=128//B
def one(f):
    import numcodecs; a=np.frombuffer(numcodecs.Zstd().decode(open(f,"rb").read()),"u1").reshape(C,B,C,B,C,B); n=lambda m: m.sum((1,3,5),dtype="u2")
    return [int(v) for v in os.path.basename(f).split(".")],np.stack([n((a==1)|(a>2)),n(a>127),n(a==2)])
def count(v,out):
    F=glob.glob(v+"/[0-9]*.[0-9]*.[0-9]*")
    with ProcessPoolExecutor(int(os.environ.get("JOBS","8"))) as e: R=list(e.map(one,F,chunksize=32))
    k=np.array([r[0] for r in R]); n=np.stack([r[1] for r in R]); t=n.astype("i8").sum((0,2,3,4)); np.savez_compressed(out,k=k,n=n,shape=json.load(open(v+"/.zarray"))["shape"])
    print("COUNT",os.path.basename(v),len(F),"chunks; papyrus %d, ink %d (%.2f %% of it), air %d"%(t[0],t[1],100*t[1]/max(t[0],1),t[2]))
def cubes(z,um,P,rg):
    """origins (voxels, even) and counts (papyrus, ink, air) of the grid's cubes; a block of 16^3 goes to the cube that holds its middle"""
    S=P*2.4/um; o=rg.random(3)*S; i,z_,y_,x_=np.nonzero(z["n"].sum(1)); k=z["k"][i]*C+np.stack([z_,y_,x_],1); c=np.floor((k*B+B/2+o)/S).astype("i8"); n=z["n"][i,:,z_,y_,x_].astype("i8")
    u,j=np.unique(c,axis=0,return_inverse=True); N=np.stack([np.bincount(j.ravel(),n[:,q],len(u)) for q in range(3)],1); return u*S-o,N,u
def bars(files):
    """scan's first 14 letters -> the voxel (level 0) a window must end at or below, from reserved.tsv and judge-thirds.tsv, the lower of the two; 0 for a scan barred whole"""
    B={}
    for f in files:
        for l in open(f,encoding="utf8"):
            v=l.rstrip("\n").split("\t")
            if len(v)>2 and v[0][:8].isdigit(): b,s=(v[1],"") if v[1].isdigit() else (v[2],v[1]); B[v[0]]=min(B.get(v[0],1e9),1e9 if b=="none" else float(b))
    return B
SHUT={"PHerc1218","PHerc0306B","PHerc0343","PHerc1451","PHerc0332"}   # nothing of these is ever taught, neither ink nor blank ground: a plan that holds one window of them is not written
def shut(R,files):
    N={v[0]:v[1] for f in files for v in (l.split("\t") for l in open(f,encoding="utf8")) if v[0][:8].isdigit()}; I={k for k,n in N.items() if n in SHUT}; assert {N[i] for i in I}>={"PHerc1218","PHerc0306B","PHerc0343","PHerc1451"},"the table names no scan of a closed scroll"
    names=tuple(n.lower() for n in SHUT)+("frag5","frag6","fragment5","fragment6"); bad=[w for r in R for _,w in r if any(p.split("/")[-2][:14] in I or any(n in p.lower().replace("0343p","") for n in names) for p in w.split() if ".zarr" in p)]
    if bad: raise SystemExit("PLANFAILED %d windows on ground that is closed for ink: %s"%(len(bad),bad[0]))
def mixed(D,n,cap,first,E,rg):
    """MIX: (eighth, scroll, key, window, counts) of all that is left of the scrolls D: n of them in eighth FIRST, evenly, none over cap of n, then the rest evenly over the eighths to E; inside an eighth the scrolls by lot, each in its own order"""
    D={a:sorted(v,key=lambda t: t[0]) for a,v in D.items()}; q=dict.fromkeys(D,0); top={a:min(len(v),int(cap*n)) for a,v in D.items()}
    while sum(q.values())<n and (o:=[a for a in D if q[a]<top[a]]): m=n-sum(q.values()); w=max(m//len(o),1); [q.__setitem__(a,q[a]+min(w,top[a]-q[a],n-sum(q.values()))) for a in o]
    for e in range(first,E):
        b={a:(0,q[a]) if e==first else tuple(int(round(q[a]+(len(v)-q[a])*(e-first-1+i)/(E-first-1))) for i in (0,1)) for a,v in D.items()}; N=[a for a,(x,y) in b.items() for _ in range(y-x)]; it={a:iter(D[a][x:y]) for a,(x,y) in b.items()}
        for i,j in enumerate(rg.permutation(len(N))): a=N[j]; _,x,c=next(it[a]); yield e,a,(e+(i+.5)/len(N))/E,x,c
def plan(spec,out,first=0):
    h=os.path.join(os.path.dirname(os.path.abspath(spec)),"HOLD")   # (a file HOLD beside SPEC: the next lists wait until it is gone, for a decision between two eighths)
    while os.path.exists(h): time.sleep(5)
    P=int(os.environ.get("P","1024")); MINP=float(os.environ.get("MINP",".02")); SHEET=float(os.environ.get("SHEET","160")); PASS=int(os.environ.get("PASS","0")); FRONTS=int(os.environ.get("FRONTS","6")); E=int(os.environ.get("EIGHTHS","8")); os.makedirs(out,exist_ok=True); L=[l.split() for l in open(spec) if l.strip() and l[0]!="#"]; need={}; F0=os.path.join(os.path.dirname(os.path.abspath(spec)),"front.tsv"); F0={v[0]:float(v[1]) for v in map(str.split,open(F0)) if v} if os.path.exists(F0) else {}; R=[[] for _ in range(E)]; S=[{} for _ in range(E)]; MX=h[:-4]+"MIX"; MX=open(MX).read().split() if os.path.exists(MX) else []; POOL={}
    sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),"..","ph2")); import near; HB=near.boxes(os.environ["HOLD"]) if os.environ.get("HOLD") else []; BZ=bars(os.environ["BARS"].split(",")) if os.environ.get("BARS") else None
    for l in (l for l in L if l[0][0]!="@"):
        name,scan,um,vol,cnt,j=l[0],l[1],float(l[2]),l[3],l[4],int(l[5]); z=np.load(cnt); z={a:z[a] for a in z.files}; rg=np.random.default_rng([PASS]+[ord(c) for c in name]); o,n,u=cubes(z,um,P,rg); g=n[:,0]>=max(MINP*np.median(n[:,0]),1); o,n,u=o[g],n[g],u[g]; m=np.lexsort((u[:,2],u[:,1],u[:,0])); o,n=o[m],n[m]; q=np.arange(len(o)); q=np.floor((q+1)*SH)>np.floor(q*SH) if (SH:=float(l[6]) if len(l)>6 else 1)<1 else q>=0; o,n=o[q],n[q]; f=min(FRONTS,len(o)); b=np.linspace(0,len(o),f+1).astype(int); rank=np.concatenate([(np.arange(y-x)+rg.random())/(y-x) for x,y in zip(b,b[1:])])
        s=int(np.ceil(P*2.4/um+8+15))//16*16; side=s+64; at=np.round((o+P*1.2/um-side/2)/2).astype("i8")*2; at=np.clip(at,0,[v-side-(v-side)%2 for v in z["shape"]])   # (first24's box for a crop, 32 voxels round it)
        w=["%d %d %d %d %s - %s %s 1 0 0 0 0 1 0 0 0 0 1 0"%(*a,side,scan,l[2],vol) for a in at.tolist()]; top=BZ[scan.split("/")[-2][:14]]/4**(int(scan.split("/")[-1])/2) if BZ else 1e9; ok=[(not HB or not near.near(x,HB)) and a[0]+side-32<=top for x,a in zip(w,at.tolist())]; key=j/E+(1-j/E)*rank
        if j==0 and name in F0: h=F0[name]; key=np.where(rank<h,rank/h/E,1/E+(rank-h)/(1-h)*(1-1/E))
        if len(l)>7:   # SCAN,UM,SHARE,FROM
            fs,fu,sh,fr=l[7].split(","); fu=float(fu); q=round(um/fu); S_=int(np.ceil(P*2.4/fu+8+15))//16*16+64; b=np.round(((o+P*1.2/um)*q-S_/2)/2).astype("i8")*2; b=np.clip(b,0,[v*q-S_ for v in z["shape"]]); own=0; lot=np.random.default_rng([PASS,1]+[ord(c) for c in name]).random(len(o))<float(sh)
            for i,a in enumerate(b.tolist()):
                if lot[i] and int(key[i]*E)>=int(fr): own+=ok[i]; w[i]="%d %d %d %d %s - %s %s %g 0 0 %g 0 %g 0 %g 0 0 %g %g"%(*a,S_,fs,fu,vol,*(1/q,.5/q-.5)*3)
            print(f"{name}: {own} of them from its scan of {fu:g} um")
        for k,x,c,y in zip(key,w,n,ok):
            if y:
                e=min(int(k*E),E-1)
                if MX and e>=first: POOL.setdefault(name,[]).append((k,x,c)); continue
                R[e].append((k,x)); c0=S[e].setdefault(name,np.zeros(4)); c0+=[1,*c]
        N=n[np.array(ok)]; print("%s: %d cubes%s; %.0f cm2, ink %.2f %% of papyrus, air %.0f %% of the known; a middling cube %.0f cells of papyrus, %.0f of ink"%(name,len(N),f", {len(o)-len(N)} left out beside held ground or over the bar" if len(N)<len(o) else "",N[:,0].sum()*um**3/SHEET/1e8,100*N[:,1].sum()/N[:,0].sum(),100*N[:,2].sum()/(N[:,0]+N[:,2]).sum(),N[:,0].mean(),N[:,1].mean()),flush=True)
    if MX:
        for e,name,k,x,c in mixed(POOL,int(MX[0]),float(MX[1]) if len(MX)>1 else .25,first,E,np.random.default_rng([PASS,first])): R[e].append((k,x)); c0=S[e].setdefault(name,np.zeros(4)); c0+=[1,*c]
    H=[([x for x in open(l[0][1:]).read().splitlines() if not HB or not near.near(x,HB)],float(l[1])) for l in L if l[0][0]=="@"]; [print("hand windows:",len(h)) for h,_ in H]; at=[0]*len(H)
    if BZ is not None: shut(R+[[(0,w) for h,_ in H for w in h]],os.environ["BARS"].split(","))
    for e in range(E):
        n=len(R[e]); tot=sum(f for _,f in H)
        for i,(h,f) in enumerate(H):
            m=round(n*f/(1-tot)) if n else 0; rg=np.random.default_rng([PASS,e,i]); q=[h[(at[i]+x)%len(h)] for x in range(m)]; at[i]+=m; R[e]+=[(e/E+(x+rg.random())/m/E,w) for x,w in enumerate(q)]; S[e]["hand"]=S[e].get("hand",np.zeros(4))+[m,0,0,0]
        R[e].sort(); f=out+"/part-%02d.lst"%e
        if e>=first: open(f,"w",newline="\n").writelines(w+"\n" for _,w in R[e])
        t=sum(S[e].values(),np.zeros(4)); print("part %02d%s: %d windows; ink %.2f %% of papyrus; %s"%(e,"" if e>=first else " (stays)",len(R[e]),100*t[2]/max(t[1],1)," ".join(f"{a} {int(c[0])}" for a,c in S[e].items())),flush=True)
        for _,w in R[e] if e>=first else []:
            v=w.split(); d=int(v[3]); r=[range(int(x)//128,(int(x)+d-1)//128+1) for x in v[:3]]; need.setdefault(v[4],set()).update((i,j,k) for i in r[0] for j in r[1] for k in r[2])
    f=open(out+"/scan.tsv","w",newline="\n"); far={(x.split("/")[-1]+("" if "@" in x else "@0")):x for x in (l.split()[0] for l in open(os.environ["REMOTE"]) if l.strip())} if os.environ.get("REMOTE") else {}
    for i,(v,s) in enumerate(sorted(need.items())):
        q=far.get("@".join(v.split("/")[-2:])); print("needs",len(s),"chunks of",v.split("/")[-2][:14],"" if q else "(not in REMOTE: must be there)"); c=f"{out}/scan-{i:02d}.chunks"; open(c,"w",newline="\n").writelines("%d %d %d\n"%k for k in sorted(s)); q and f.write(f"{q}\t{c}\n")
    print("PLANDONE",sum(len(r) for r in R),"windows")
def solid(spec,txt):
    import re; U={l.split()[0]:float(l.split()[2]) for l in open(spec) if l.strip() and l[0] not in "#@"}; n=p=k=0
    for m in re.finditer(r"^(\S+): (\d+) cubes.*a middling cube (\d+) cells of papyrus, (\d+) of ink",open(txt).read(),re.M): c=int(m[2]); f=(U[m[1]]/9.6)**3; n+=c; p+=c*int(m[3])*f; k+=c*int(m[4])*f
    print("%d,%d,4"%(p/n,max(k/n,1000)))
def late(P):
    """late DIR: the windows of DIR/pass/part-00 to -06.lst that were not trained (their chunks never came: DIR/fed-K holds the order, DIR/ends how many) go to the end of part-07.lst"""
    X=[]
    for l in open(P+"/ends"):
        k,o,e=map(int,l.split())
        if k<7: L=open(f"{P}/pass/part-0{k}.lst").read().splitlines(); q=set(np.fromfile(f"{P}/fed-{k}","<u4")[:e-o].tolist()); X+=[a for i,a in enumerate(L) if i not in q]
    open(P+"/pass/part-07.lst","a",newline="\n").writelines(a+"\n" for a in X); print(len(X),"windows whose chunks had not come are put to the end of the last eighth")
def seen(P,n):
    """seen DIR K: what the first K eighths have taught, cubes a scroll or label set (those of ends; the start weights' own history is not in it); DIR/again: the eighth before which the net went back to the start weights, what came before it does not count"""
    import re; from collections import Counter; S=Counter(); z=int(open(P+"/again").read()) if os.path.exists(P+"/again") else 0; nm=lambda p: re.sub(r"(-ink3d-v1)?\.zarr.*","",p.split("/dense/" if "/dense/" in p else "/lab/")[-1])
    for l in open(P+"/ends"):
        k,o,e=map(int,l.split())
        if z<=k<int(n): L=open(f"{P}/pass/part-0{k}.lst").read().splitlines(); S.update(("fine " if float(w[6])<3.5 else "",nm(w[7])) for w in (L[i].split() for i in np.fromfile(f"{P}/fed-{k}","<u4")[:e-o]))
    N={nm(w[3]):w[0] for w in (l.split() for l in open(P+"/spec.tsv") if l[0]!="@") if w[3]!="-"}; T=Counter()
    for (f,a),b in sorted(S.items()): print(b,f+a,N.get(a,"by hand"),sep="\t"); T[N.get(a,"hand labels")]+=b
    print(sum(S.values()),"cubes:",", ".join(f"{a} {b}" for a,b in T.items()))
if __name__=="__main__": {"seen":lambda a: seen(*a),"late":lambda a: late(*a),"count":lambda a: count(*a),"solid":lambda a: solid(*a),"plan":lambda a: plan(a[0],a[1],*map(int,a[2:3]))}[sys.argv[1]](sys.argv[2:])
