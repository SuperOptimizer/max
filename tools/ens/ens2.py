# ens2.py WIN.tsv OUT: every inked sheet laid into the scans the windows read (conf-ens.py's transforms; soft3d.py finds the face there, +- 5 voxels along the normal), cut to the windows' cubes. A folder OUT/SET.SCAN for each: SHEET.npz (p: f32 z y x of the nodes, nan outside; m: the mean's u8 map, half size; at: its place), sheets.tsv (sheet, order)
import os,sys,json,re,collections,numpy as np
from concurrent.futures import ProcessPoolExecutor
H=os.path.expanduser("~/ink/ph2/"); sys.path[:0]=[H+"soft",H+"../max/tools"]; import ens1
def conf(): C={}; a=sys.argv; sys.argv=["x",H+"conf-ens.py"]; exec(open(H+"conf-ens.py").read(),C); sys.argv=a; return C
def tf(C,kind,f):
    if kind in ("own","own4"): return (lambda x:x) if kind=="own" else (lambda x:4*x+1.5)
    if kind=="vct": sys.path.insert(0,C["VCT"]); import align; t=align.Transform(f); return lambda x:t(x[:,::-1])[:,::-1]
    from tps import Reg; r=Reg(f); g=r.fwd if kind=="fwd" else r.inv; return lambda x:g(x[:,::-1])[:,::-1]
SIDE=lambda um: int(int(np.ceil(1024*2.4/um*np.exp(.06)+8+15))//16*16)+64
FWD={"P172","P172b","PHerc1585p","PHerc1592p"}   # the layer order that looks from the core's side, a scroll as one (ens1.py: share of the area whose d_row x d_col points to the centre of curvature: .99, 1.00, .81, .93 there; .00 to .33 on all others: reverse)
M=14; _C=None
def one(a):
    global _C
    s,k,d,scan,um,kind,tr,W,CL=a
    if _C is None: _C=conf()
    q=ens1.maps(s,k)
    if q is None: return None
    m=ens1.mesh(f"{d}/{k}"); J=json.load(open(f"{d}/{k}/meta.json")); st=1/J["scale"][0]; r=max(1,int(round(9/st))); m=m[::r,::r]; st*=r; ok=np.isfinite(m).all(-1); lab=ens1.SET[s][1]
    near=np.zeros(ok.shape,bool); hw=SIDE(um)/2*um/lab+30   # only what lies by a window is carried over (its middle in the labels' voxels)
    for c in CL: near|=(np.abs(np.nan_to_num(m,nan=-1e9)-c)<hw).all(-1)
    ok&=near; m=np.where(ok[...,None],m,np.nan)
    if ok.sum()<12: return None
    p=np.full(m.shape,np.nan,np.float32); y=tf(_C,kind,tr)(m[ok].astype(np.float64)); fine=um<4; us=4*um if fine else um; y=(y-1.5)/4 if fine else y; p[ok]=y; D=SIDE(um)/(4 if fine else 1); lo=W/(4 if fine else 1)
    lo0,hi0=y.min(0),y.max(0); w=lo[((lo<hi0)&(lo+D>lo0)).all(1)]; keep=np.zeros(ok.shape,bool)
    for o in w: keep|=((p>o+M)&(p<o+D-M)).all(-1)   # (nan compares false)
    if keep.sum()<12: return None
    i,j=np.nonzero(keep); i0,i1,j0,j1=max(i.min()-1,0),i.max()+2,max(j.min()-1,0),j.max()+2; p=np.where(keep[...,None],p,np.nan)[i0:i1,j0:j1]
    t=2 if "full" in (q.files if hasattr(q,"files") else q) else 4; px=st*lab/9.362; o="fwd" if s in FWD else "rev"; g=q[o]; h,wd=g.shape   # t: pixels of 9.362 um in one of the map's
    a0,b0=max(int(i0*px/t)-1,0),max(int(j0*px/t)-1,0); g=g[a0:int(np.ceil(i1*px/t))+2,b0:int(np.ceil(j1*px/t))+2]
    e=f"{OUT}/{s}.{scan}"; os.makedirs(e,exist_ok=True); np.savez_compressed(f"{e}/{k}.npz",p=p,m=g,at=np.array([a0,b0,t,i0,j0,px,st*lab/us])); z=np.median(np.linalg.norm(np.diff(p,axis=0),axis=-1)[np.isfinite(np.diff(p,axis=0)).all(-1)]) if len(p)>1 else 0
    return s,scan,k,o,int(keep.sum())*(st*lab*1e-4)**2,us,float(z*us/(st*lab)),len(w),os.path.getsize(f"{e}/{k}.npz")
def init(o): global OUT; OUT=o
if __name__=="__main__":
    C=conf(); W=collections.defaultdict(list); Z=collections.defaultdict(list)
    for l in open(sys.argv[1]):
        f=l.rstrip("\n").split("\t"); A=np.array(f[7:19],float).reshape(3,4); c=A[:,:3]@np.array(f[3:6],float)+A[:,3]; Z[f[0][4:],f[1],float(f[2])].append(np.array(f[3:6],float)); W[f[0][4:],f[1],float(f[2])].append(np.floor((c-SIDE(float(f[2]))/2)/2+.5)*2)
    J=[]
    for (s,scan,um),L in W.items():
        r=[x for x in C["ITEMS"]["ens-"+s]["read"] if x[0]==scan][0]; d=ens1.SET[s][0]; d=d if ":" in d else ens1.H+d; L=np.maximum(np.array(L),0)
        J+=[(s,k,d,re.search(r"/(20\d{12})-",scan)[1],um,r[2],r[3],L,np.array(Z[s,scan,um])) for k in sorted(os.listdir(d)) if k[0]=="s" and os.path.isdir(f"{d}/{k}")]
    T=collections.defaultdict(lambda:[0,0.,0,[]]); R=collections.defaultdict(list)
    with ProcessPoolExecutor(8,initializer=init,initargs=(sys.argv[2],)) as e:
        for r in e.map(one,J,chunksize=2):
            if r: t=T[r[0],r[1],r[5]]; t[0]+=1; t[1]+=r[4]; t[2]+=r[8]; t[3].append(r[6]); R[f"{r[0]}.{r[1]}"].append(f"{r[2]}\t{r[3]}")
    for k,v in R.items(): open(f"{sys.argv[2]}/{k}/sheets.tsv","w",newline="\n").write("sheet\torder\n"+"\n".join(v)+"\n")
    for k,t in sorted(T.items()): print("%-14s %s %.3f um %4d sheets %7.1f cm2 in the windows, %6.1f MB; step against the mesh's own %.3f"%(*k,t[0],t[1],t[2]/1e6,np.median(t[3])),flush=True)
    print("%.0f cm2, %.0f MB"%(sum(t[1] for t in T.values()),sum(t[2] for t in T.values())/1e6))
