"""match.py CONF.py WINDOWS.tsv OUT [LABELS]: (Linux) windows.py's windows as the trainer's list: each window's matrix mended by matching the papyrus itself, OUT.lst (a line of BLOCKS each, in WINDOWS' order) and OUT.boxes
(the held-out boxes of every item, by the names of its scans and labels). A transform alone may be off by tens of um; a label on the next sheet teaches wrong.
Labelled cells, up to 3 in each block of 1024^3 of the labels' voxels that holds windows, are matched as in tools/fineplace.py (64^3 voxels, bands of .7 to 4 voxels, +- 8). A window takes the median shift of the matches (r > .5) within
1536 voxels of its middle, if there are two or more, half of them within 10 um of it; else it is dropped. Items read from the labels' own scan need none. Paris 4's
windows that lie in blocks of the dense map get it too (MAPZ: its zarr).
LABELS: the folder the label zarrs lie in. SCANS (environment): the folder of the scans. JOBS. Boxes of both scans are fetched by volget.py (VOLGET: where to; the labels' scan into VOLGET/match, since the trainer may read the plain one of the same name)"""
import os,re,sys,numpy as np
H=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,H+"/.."); import fineplace as fp; import volget; from volget import Vol,GOT; from tps import Reg; from concurrent.futures import ThreadPoolExecutor
C={}; exec(open(sys.argv[1]).read(),C); win,out=sys.argv[2:4]; LD=(sys.argv+["/root/lab/set2"])[4]; SD=os.environ.get("SCANS","/root/scans"); SIDE=lambda um: int(int(np.ceil(1024*2.4/um*np.exp(.06)+8+15))//16*16)+64
W=[l.rstrip("\n").split("\t") for l in open(win)]; grp={}
for i,w in enumerate(W): grp.setdefault((w[0],w[1],w[2]),[]).append(i)
MAP=os.environ.get("MAPZ","/root/p4map/0"); mb=C["ITEMS"].get("map"); MB=set(map(tuple,(np.loadtxt(mb["blocks"],int)[:mb["first"],:3]//2048).tolist())) if mb else set(); lines=[None]*len(W); nb=0
local=lambda p: p if p.startswith("/") else f"{SD}/{p.split('/')[-1]}/0"
def tf(kind,f):
    if kind=="vct": sys.path.insert(0,C["VCT"]); import align; T=align.Transform(f); return T
    r=Reg(f); return r.fwd if kind=="fwd" else r.inv
g=np.stack(np.meshgrid(*[np.linspace(-128,128,3)]*3,indexing="ij"),-1).reshape(-1,3); X=np.c_[g,np.ones(len(g))]
for (name,scan,sum_),I in grp.items():
    if name=="map":
        for i in I: d=SIDE(2.4); o=np.array([float(v) for v in W[i][3:6]])-d/2; lines[i]=" ".join(map(str,[*o.astype(int),d,local(scan),MAP,"2.4 -"]))
        print(f"{name:13s} {len(I)} windows"); continue
    it=C["ITEMS"][name]; r=[q for q in it["read"] if q[0]==scan][0]; um=float(it["um"]); us=float(sum_); ctr=np.array([[float(v) for v in W[i][3:6]] for i in I]); A=np.array([[float(v) for v in W[i][7:19]] for i in I]).reshape(-1,3,4); keep=np.ones(len(I),bool)
    if r[2] not in ("own","own4"):
        K=np.load(it["cells"]) if isinstance(it["cells"],str) else it["cells"]; K=np.asarray(K); k=K[:,:3].astype(int); b=k//8; hb={tuple(q) for q in np.floor(ctr/1024).astype(int)}; pick=[]
        for q in sorted(hb):
            j=np.flatnonzero((b==q).all(1)); j=j[np.argsort(-K[j,3])][:24]; rng=np.random.default_rng(q.__hash__()&0xffff); pick+=list(rng.permutation(j)[:3])
        c=k[pick]*128+64; F=tf(r[2],r[3]); Y=F((g[None]+c[:,None]).reshape(-1,3)[:,::-1].astype(float))[:,::-1].reshape(len(c),-1,3); J=np.stack([np.linalg.lstsq(X,y,rcond=None)[0] for y in Y]); J[:,3]-=np.einsum("nk,nkj->nj",c,J[:,:3])
        lv=2 if us<4 else 0; root0=volget.ROOT; volget.ROOT=root0+"/match"; a=Vol(it["scan"][0].replace("aws:",""),it["scan"][2]); volget.ROOT=root0; v=Vol(scan.replace("aws:",""),lv); f=2**lv; top=np.array(v.shape)*f; ok=((Y.min(1)>16)&(Y.max(1)<top-16)).all(1)
        with ThreadPoolExecutor(int(os.environ.get("JOBS","16"))) as ex: Q=list(ex.map(lambda i: fp.match(a,v,f,J[i],c[i]) if ok[i] else (-1,np.zeros(3)),range(len(c))))
        R=np.array([q[0] for q in Q]); S=np.array([q[1] for q in Q]); good=R>.5; sh=[]; sp=[]
        for n in range(len(I)):
            j=np.flatnonzero(good&(np.sqrt(((c-ctr[n])**2).sum(1))<1536)); 
            if len(j)<2: keep[n]=False; continue
            m=np.median(S[j],0); d=np.sqrt(((S[j]-m)**2).sum(1))*um
            if np.median(d)>10 or np.abs(m).max()>7: keep[n]=False; continue
            A[n][:,3]+=A[n][:,:3]@m; sh.append(np.sqrt((m**2).sum())*um); sp.append(np.median(d))
        print(f"{name:13s} {scan.split('/')[-1][:14]}: {len(c)} places, {good.sum()} match (r median {np.median(R[good]) if good.any() else 0:.2f}); shift median {np.median(sh) if sh else 0:.1f} um, most {max(sh,default=0):.1f}; matches within {np.median(sp) if sp else 0:.1f} um of their median; {(~keep).sum()} of {len(I)} windows dropped; {GOT[0]/1e9:.2f} GB so far",flush=True)
        np.savetxt(f"{out}-{name}-{scan.split('/')[-1][:14]}.shifts",np.c_[c,R,S],fmt="%d %d %d %.3f %.2f %.2f %.2f")
    else: print(f"{name:13s} {scan.split('/')[-1][:14]}: the labels' own scan, {len(I)} windows",flush=True)
    top=np.array(C["SHAPES"](scan)); d=SIDE(us)
    for n,i in enumerate(I):
        if not keep[n]: continue
        M=A[n]; o=np.floor((M[:,:3]@ctr[n]+M[:,3]-d/2)/2+.5).astype(int)*2; o=np.minimum(np.maximum(o,0),(top-d)//2*2); B=np.linalg.inv(M[:,:3]); both=mb and scan==mb["scan"][0] and all(tuple(k) in MB for k in np.ndindex(*(((o+d-1)//2048)+1)) if (np.array(k)>=o//2048).all()); nb+=bool(both); lines[i]=" ".join(map(str,[*o,d,local(scan),MAP if both else "-",sum_,f"{LD}/{W[i][19]}.zarr",*("%.9g"%v for v in np.c_[B,-B@M[:,3]].ravel())]))
done=set()
for n,it in C["ITEMS"].items():
    if n=="map": continue   # (the same boxes as p4's)
    for f in it["hold"]:
        for l in open(f):
            if not l.strip() or l[0]=="#": continue
            b=np.array([float(v) for v in l.split()[:6]]); nm=it["scan"][0].split("/")[-1]
            for name,um,F in [(it["lab"]+".zarr",it["um"],lambda x:x)]+[(q[0].split("/")[-1],q[1],{"own":lambda x:x,"own4":lambda x:4*x+1.5}.get(q[2]) or (lambda x,T=tf(q[2],q[3]) if q[2] not in ("own","own4") else None: T(x[:,::-1])[:,::-1])) for q in it["read"]]:
                e=np.array([[b[3*((k>>a)&1)+a] for a in range(3)] for k in range(8)]); y=F(e); done.add(" ".join(["%d"%v for v in np.floor(y.min(0))]+["%d"%v for v in np.ceil(y.max(0))]+[str(um),name]))
open(out+".boxes","w").write("\n".join(sorted(done))+"\n"); L=[l for l in lines if l]; open(out+".lst","w").write("\n".join(L)+"\n"); open(out+".item","w").write("\n".join(W[i][0] for i,l in enumerate(lines) if l)+"\n"); print(len(L),"of",len(W),"windows,",nb,"of the labelled ones with the dense map too;",len(done),"boxes; MATCHDONE")
