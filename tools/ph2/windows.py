"""windows.py CONF.py OUT.tsv: the windows of the 2.4 um net's long run (docs/ink-train.md, "Phase 2"): which place of which item, from which scan. Seeded; reads label cells and transforms alone, no scan.
CONF.py sets
  N        windows in all;   BLOCK (1): one matrix for so many cells a side
  ITEMS    name: dict(cells=npy of rows z y x labelled ink in cells of 128 of the labels' scan, lab=label zarr, scan=the labels' own scan (path, um, level), um=the labels' voxel, share=its part of N (or passes=how often a cell is seen, on the average),
           read=[(scan path, um, kind, transform)], hold=[files of boxes in the labels' voxels], move=how far (um) a window may be moved into its scan;
           or grid=a core's side in um (scored places: the grid of cores that hold labelled cells, each once), pick=as many of them at random;
           or blocks=a list of z y x side, first=so many of them: windows of the dense map, no labels)     kind: own4 (the labels lie on its level 2), own, fwd, inv (tools/tps.py), vct (vctomo-align's align.py beside its transforms)
Rules kept here, and again by the trainer (--hold): no window within 2.5 mm of a held-out box; none that reaches a barred z of the scan it is read from or of the labels' own (data/reserved.tsv); a scan that is not listed there is refused.
An item's windows follow its cells: the cell seen least so far is next, the window's middle lies up to half a cell from its own, and every cell counts by the share of it that lies in the window. Where an item can be read from two scans, blocks of 512^3 of the
labels' voxels go to one or the other, half and half, so that no place is fetched twice; a place its scan does not hold goes to the other.
OUT: item, scan, um, z y x of the middle in the labels' voxels, the labels' um, then the matrix 3 x 4 (z y x) from the labels' voxels to the scan's, by the transform alone (match.py mends its shift), the labels' zarr"""
import os,re,sys,numpy as np
H=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,H+"/.."); from tps import Reg; from reserved import table
C={}; exec(open(sys.argv[1]).read(),C); T=table(H+"/../../data/reserved.tsv"); W=1024*2.4; SIDE=lambda um: int(int(np.ceil(1024*2.4/um*np.exp(.06)+8+15))//16*16)+64
bar=lambda p: T[re.search(r"/(20\d{12})-",p)[1]][1] if re.search(r"/(20\d{12})-",p) else T[re.search(r"/(frag\d+)/",p)[1]][1]
def shape(p):
    import json; f=C["SHAPES"](p); return np.array(f)
def tf(kind,f):
    if kind in ("own","own4"): return (lambda x: x) if kind=="own" else (lambda x: 4*x+1.5)
    if kind=="vct": sys.path.insert(0,C["VCT"]); import align; t=align.Transform(f); return lambda x: t(x[:,::-1])[:,::-1]
    r=Reg(f); g=r.fwd if kind=="fwd" else r.inv; return lambda x: g(x[:,::-1])[:,::-1]
G=np.stack(np.meshgrid(*[np.linspace(-128,128,3)]*3,indexing="ij"),-1).reshape(-1,3); X=np.c_[G,np.ones(len(G))]
OUT=[]; tot=0
for name,I in C["ITEMS"].items():
    if "blocks" in I:   # the dense map: windows anywhere in its first blocks of 2048^3, as many in each, in turn (blocks.py laid them clear of the held-out boxes)
        rng=np.random.default_rng([C.get("SEED",1),*name.encode()]); b=np.loadtxt(I["blocks"],int)[:I["first"]]; n=int(round(I["share"]*C["N"])); d=SIDE(I["um"]); tot+=n
        for i in range(n): k=b[i%len(b)]; c=k[:3]+2*rng.integers(0,(k[3]-d)//2+1,3)+d/2; OUT.append("\t".join([name,I["scan"][0],str(I["um"]),*("%.2f"%v for v in c),str(I["um"]),*"1 0 0 0 0 1 0 0 0 0 1 0".split(),"-"]))
        print(f"{name:9s} {len(b)} blocks of 2048^3, {n} windows"); continue
    rng=np.random.default_rng([C.get("SEED",1),*name.encode()]); K=np.load(I["cells"]) if isinstance(I["cells"],str) else I["cells"]; K=np.asarray(K)[:,:5]; k=K[:,:3].astype(int); um=I["um"]; h=.5*W/um   # half a window, in the labels' voxels
    hold=np.array([[float(v) for v in l.split()[:6]] for f in I.get("hold",[]) for l in open(f) if l.strip() and l[0]!="#"]).reshape(-1,6); ob=bar(I["scan"][0]+"/"); ob=None if ob is None else ob/2**I["scan"][2]
    F=[tf(r[2],r[3]) for r in I["read"]]; S=[shape(r[0]) for r in I["read"]]; B=[bar(r[0]+"/") for r in I["read"]]
    ctr=k*128.+64; J=[]
    bl=C.get("BLOCK",1); ub,ib=np.unique(k//bl,axis=0,return_inverse=True); ib=ib.ravel(); cb=(ub+.5)*128*bl if bl>1 else ctr[np.argsort(ib)] if len(ub)==len(ctr) else None; Xb=np.c_[G*bl,np.ones(len(G))]
    for f,r,s,b in zip(F,I["read"],S,B):   # each cell's matrix (or that of the BLOCK^3 cells it lies in: many cells, a slow transform), and whether a window round it lies in the scan, below its bar
        Y=np.concatenate([f((G[None]*bl+c[:,None]).reshape(-1,3)) for c in np.array_split(cb,max(1,len(cb)//500))]).reshape(len(cb),-1,3); j=np.stack([np.linalg.lstsq(Xb,y,rcond=None)[0] for y in Y]); j[:,3]-=np.einsum("nk,nkj->nj",cb,j[:,:3]); J.append(j.transpose(0,2,1)[ib])
    n=int(round(I["share"]*C["N"])) if "share" in I else None; seen=np.zeros(len(k)); dead=np.zeros(len(k),bool); w=[]; key={tuple(c):i for i,c in enumerate(k)}
    if "grid" in I:   # scored places: the cores, each once, as they lie; those too near the scan's edge are moved in
        e=I["grid"]/um; g=np.unique(np.floor(ctr/e).astype(int),axis=0); g=g[np.sort(rng.permutation(len(g))[:I.get("pick",len(g))])]; no=0
        for c in (g+.5)*e:
            i=np.abs(ctr-c).max(1).argmin(); A=J[0][i]; d=SIDE(I["read"][0][1]); p=A[:,:3]@c+A[:,3]; o=np.floor(p-d/2); top=S[0].astype(float); top[0]=min(top[0],B[0] or 1e9); o2=np.minimum(np.maximum(o,0),top-d); c2=np.linalg.solve(A[:,:3],o2+(p-o)-A[:,3])
            if (o2<0).any() or (ob is not None and c2[0]+h*1.07+40>=ob): no+=1; continue
            w.append((name,0,c2,A))
        print(f"{name:9s} {len(k):6d} cells, {len(w)} cores of {I['grid']/1e3:.2f} mm hold them, {no} left out (barred, or outside the scan)"); tot+=len(w); OUT+=["\t".join([x[0],I["read"][0][0],str(I["read"][0][1]),*("%.2f"%v for v in x[2]),str(um),*("%.9g"%v for v in x[3].ravel()),I["lab"]]) for x in w]; continue
    while True:
        live=np.nonzero(~dead)[0]
        if not len(live) or (len(w)>=n if n is not None else seen[live].mean()>=I["passes"]): break
        i=live[np.argmin(seen[live]+1e-6*rng.random(len(live)))]; done=False
        for t in range(24):
            c=ctr[i]+rng.uniform(-64,64,3)*(1 if t<16 else .3); q=(c//512).astype(int); first=int((q*np.array([73856093,19349663,83492791])).sum()%2) if len(F)>1 else 0
            if len(hold) and ((c-h*1.07-2500/um-40<hold[:,3:])&(c+h*1.07+2500/um+40>hold[:,:3])).all(1).any(): continue
            for a in ([first,1-first] if len(F)>1 else [0]):
                A=J[a][i]; d=SIDE(I["read"][a][1]); p=A[:,:3]@c+A[:,3]; o=np.floor(p-d/2); top=S[a].astype(float).copy()
                if B[a] is not None: top[0]=min(top[0],B[a])
                o2=np.minimum(np.maximum(o,0),top-d); 
                if (np.abs(o2-o)*I["read"][a][1]>I.get("move",400)).any() or (o2<0).any(): continue   # (moved into the scan, by .4 mm at most, or as far as the item says)
                c2=np.linalg.solve(A[:,:3],o2+(p-o)-A[:,3]); 
                if ob is not None and c2[0]+h*1.07+40>=ob: continue
                if len(hold) and ((c2-h*1.07-2500/um-40<hold[:,3:])&(c2+h*1.07+2500/um+40>hold[:,:3])).all(1).any(): continue
                done=True; break
            if done: break
        if not done: dead[i]=True; continue
        lo=np.floor((c2-h)/128).astype(int); V=[np.clip(np.minimum((q+1)*128,c2[a_]+h)-np.maximum(q*128,c2[a_]-h),0,128)/128 for a_ in range(3) for q in [np.arange(lo[a_],lo[a_]+4)]]
        for e in np.ndindex(4,4,4):   # the share of each cell that lies in the window
            j=key.get(tuple(lo+np.array(e)))
            if j is not None: seen[j]+=V[0][e[0]]*V[1][e[1]]*V[2][e[2]]
        w.append((name,a,c2,A))
    if n is not None and len(w)<n: print(name,"only",len(w),"windows of",n)
    by=[sum(x[1]==a for x in w) for a in range(len(F))]; tot+=len(w)
    print(f"{name:9s} {len(k):6d} cells, {dead.sum()} out of reach (held out, barred or outside); {len(w):6d} windows, each cell seen {seen[~dead].mean():.2f} times (a tenth of them under {np.quantile(seen[~dead],.1):.2f}); from "+", ".join(f"{I['read'][a][0].split('/')[-1][:14]} {b}" for a,b in enumerate(by)),flush=True)
    for x in w: OUT.append("\t".join([x[0],I["read"][x[1]][0],str(I["read"][x[1]][1]),*("%.2f"%v for v in x[2]),str(um),*("%.9g"%v for v in x[3].ravel()),I["lab"]]))
np.random.default_rng(C.get("SEED",1)).shuffle(OUT); open(sys.argv[2],"w",newline="\n").write("\n".join(OUT)+"\n"); print(tot,"windows")
