"""pick.py KIT OUT: the generalization bench's places (docs/ink3d.md). For each unit (a scroll, or the four fragments as one) of UNITS: up to NV cells of 128^3 to score on, from blocks of 512^3 drawn at random, five a block at the most; then up to NT cells to train on, in
random clusters of 2^3 cells, none within 3 cells (384 voxels, 3 to 3.6 mm between middles) of a scored one. Labels alone are read, no scan. Out: KIT's label volumes are left as they are; OUT/UNIT-tr-c8.zarr and -va-c8.zarr are their coarse arrays (the maxima over 8^3)
with all but the chosen cells 0, which is what makes src/train.c draw from those cells alone; OUT/UNIT.lab: the label volume's chunks to send; OUT/UNIT.ct: the scan's chunks to fetch (each chosen cell and its 26 neighbours); units.json. Held-out boxes with 2.5 mm and a
crop's reach round them, and barred z (data/reserved.tsv), are kept clear"""
import sys,os,json,numpy as np
H=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,H+"/.."); from reserved import table; from zr import read
KIT,OUT=sys.argv[1:3]; T=table(H+"/../../data/reserved.tsv"); D=H+"/../../data/"; NV,NT=60,400; os.makedirs(OUT,exist_ok=True)
V=lambda s,v,l=0: f"{s}/volumes/{v}-masked.zarr/{l}"
#      name: (label volume, scan, um, hold-out file, fold: left out of fold f's training; -1: never trained on nor used to choose)
U={"0841":("all-pherc0841-v2",V("PHerc0841","20250821151531-9.366um-1.2m-113keV"),9.366,None,0),"0009b":("all-pherc0009b-v2",V("PHerc0009B","20250521125136-8.640um-1.2m-116keV"),8.64,None,0),
"1667":("all-pherc1667-v3",V("PHerc1667","20251217075048-2.399um-0.2m-78keV",2),9.596,"holdout-1667.tsv",0),"0500p2":("all-pherc0500p2-v3",V("PHerc0500P2","20250820143440-9.362um-1.2m-113keV"),9.362,None,0),
"0814":("all-pherc0814-v2",V("PHerc0814","20250804134230-9.362um-1.2m-113keV"),9.362,"holdout-0814.tsv",1),"0172":("pherc0172-nader-chen",V("PHerc0172","20241024131839-7.910um-53keV"),7.91,None,1),
"0846a":("all-pherc0846a-v2",V("PHerc0846A","20250728152254-9.362um-1.2m-113keV"),9.362,None,1),"0846b":("all-pherc0846b-v3",V("PHerc0846B","20250804142305-9.362um-1.2m-113keV"),9.362,None,1),
"0139":("all-pherc0139-v4",V("PHerc0139","20250728140407-9.362um-1.2m-113keV"),9.362,None,2),"p4":("all-pherc-p4-gp25",V("PHercParis4","20260411134726-2.400um-0.2m-78keV",2),9.6,"holdout-p4.tsv",2),
"1447":("pherc1447-nader",V("PHerc1447","20250521151220-8.640um-1.2m-116keV"),8.64,None,2),
**{f"frag{i}":(f"set/frag{i}-ir",f"frag{i}",9.36,None,2) for i in (1,2,3,4)},
"0306b":("all-pherc0306b-v3",V("PHerc0306B","20250521133212-8.640um-1.2m-116keV"),8.64,None,-1),"0343":("pherc0343-chen",V("PHerc0343","20250521140437-8.640um-1.2m-116keV"),8.64,None,-1)}
def put(p,shape,a):   # a zarr v2 without compression: chunks of 128^3 that hold something
    os.makedirs(p,exist_ok=True); json.dump(dict(zarr_format=2,shape=shape,chunks=[128]*3,dtype="|u1",compressor=None,fill_value=0,order="C",filters=None),open(p+"/.zarray","w"))
    for k in np.ndindex(*[-(-s//128) for s in a.shape]):
        c=a[tuple(slice(128*i,128*i+128) for i in k)]
        if c.any(): b=np.zeros((128,)*3,"u1"); b[tuple(slice(0,s) for s in c.shape)]=c; b.tofile(p+"/%d.%d.%d"%k)
J={}
for n,(lab,scan,um,hold,fold) in U.items():
    rng=np.random.default_rng([20261226,*n.encode()]); p=f"{KIT}/{lab}"; s8=json.load(open(p+"-c8.zarr/.zarray"))["shape"]; s=json.load(open(p+".zarr/.zarray"))["shape"]; a=read(p+"-c8.zarr",0,0,0,*s8); e=[-(-x//16)*16 for x in s8]; b=np.zeros(e,"u1"); b[:s8[0],:s8[1],:s8[2]]=a
    q=b.reshape(e[0]//16,16,e[1]//16,16,e[2]//16,16); k=(q>0).sum((1,3,5)); i=(q>127).sum((1,3,5)); C=np.argwhere(k*200>=4096); I=i[tuple(C.T)]
    ok=np.ones(len(C),bool); r=(64+1.9*64*9.6/um*1.0)   # a crop's reach from its cell's middle: half a cell, and half a crop of 128 turned any way
    if hold:
        B=np.array([[float(v) for v in l.split()[:6]] for l in open(D+hold) if l.strip() and l[0]!="#"]); m=C*128.+64; g=r+2500/um
        ok&=~((m[:,None]-g<B[None,:,3:])&(m[:,None]+g>B[None,:,:3])).all(2).any(1)
    sid=scan.split("/")[2][:14] if "/" in scan else scan; bar=T[sid][1]
    if bar is not None: ok&=(C[:,0]*128+64+r+130<bar)   # (and the chunks round it)
    C,I=C[ok],I[ok]; nv,nt=(NV,NT) if not n.startswith("frag") else (15,100)
    if fold<0: nv,nt=200,0
    blk=C//4; ub,g=np.unique(blk,axis=0,return_inverse=True); g=g.ravel(); va=[]
    for j in rng.permutation(len(ub)):
        c=np.nonzero((g==j)&(I>=8))[0]   # (scored cells hold some ink; their blank is what the strokes leave)
        if len(va)>=nv: break
        va+=rng.permutation(c)[:5].tolist()
    va=np.array(va[:nv]); cv=C[va]; far=np.array([np.abs(cv-c).max(1).min()>=3 for c in C]) if nt else np.zeros(len(C),bool); tr=[]
    F=np.nonzero(far)[0]; ub,g=np.unique(C[F]//2,axis=0,return_inverse=True); g=g.ravel()
    for j in rng.permutation(len(ub)) if len(F) else []:
        if len(tr)>=nt: break
        tr+=F[g==j].tolist()
    tr=np.array(tr[:nt],int)
    for nm,x in (("tr",tr),("va",va)):
        if not len(x): continue
        m=np.zeros(k.shape,"u1"); m[tuple(C[x].T)]=1; put(f"{OUT}/{n}-{nm}-c8.zarr",s8,(b*np.kron(m,np.ones((16,)*3,"u1")))[:s8[0],:s8[1],:s8[2]])
    A=np.concatenate([C[tr],cv]); N=np.unique((A[:,None]+np.stack(np.meshgrid(*[[-1,0,1]]*3,indexing="ij"),-1).reshape(1,-1,3)).reshape(-1,3),axis=0); N=N[(N>=0).all(1)&(N*128<np.array(s)).all(1)]
    if bar is not None: assert (N[:,0].max()+1)*128<=bar
    np.savetxt(f"{OUT}/{n}.ct",N,"%d",newline="\n"); have=[x for x in ("%d.%d.%d"%tuple(c) for c in N) if os.path.exists(f"{p}.zarr/{x}")]; open(f"{OUT}/{n}.lab","w",newline="\n").write("".join(f"{lab}.zarr/{x}\n" for x in [".zarray"]+have))
    J[n]=dict(lab=lab,scan=scan,um=um,fold=fold,shape=s,train=len(tr),val=len(va),blocks=len(np.unique(cv//4,axis=0)),chunks=len(N)); print(n,J[n],"cells in all",len(C),flush=True)
json.dump(J,open(OUT+"/units.json","w"),indent=1)
