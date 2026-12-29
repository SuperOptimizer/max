"""listpos.py ID UM: do pieces of different lists lie right to each other? A value a node (mean of three nets at the node's pixel) and the list it came from, over the whole strip; where two lists meet, the correlation of neighbouring nodes across the border, with one side moved along the border by -4 .. 4 nodes, against the same inside one list (28 December: PHerc1218's six lists, 42,227 pieces, all highest at 0). And: read ground moved by a node must spill over the counted ground, unmoved it must not. Shows no ink"""
import os,sys,glob,itertools,numpy as np,pyarrow.parquet as pq
os.chdir(os.path.expanduser("~/inkgen/atlas")); ID,um=sys.argv[1],float(sys.argv[2]); N=f"new/{ID}/"; h,w=map(int,open(N+"s.txt").read().split()[:2]); f=8*um/9.362; F=sorted(glob.glob(f"strips/{ID}/maps/*.parquet")); lst=lambda p:os.path.basename(p).split("-")[1]; names=sorted(set(map(lst,F)))
V=np.full((h,w),np.nan,"f4"); I=np.zeros((h,w),"u1"); two={}
for p in F:
    l=names.index(lst(p))+1; t=pq.read_table(p)
    for i in range(t.num_rows):
        T,L,H,W=(t[c][i].as_py() for c in ("top","left","height","width")); g=[np.frombuffer(t[c][i].as_buffer(),"u1").reshape(H,W) for c in ("v3_core","v4_core","st_core")]
        r=np.arange(int(np.ceil(T/f)),h); y=(r*f+.5).astype(int)-T; k=(y>=0)&(y<H); r,y=r[k],y[k]; c=np.arange(int(np.ceil(L/f)),w); x=(c*f+.5).astype(int)-L; k=(x>=0)&(x<W); c,x=c[k],x[k]; a=[q[np.ix_(y,x)] for q in g]; m=np.minimum.reduce(a)>0; v=(a[0].astype("f4")+a[1]+a[2]-3)/762; q=np.ix_(r,c); o=I[q]; b=m&(o>0)&(o!=l)
        if b.any(): e=V[q][b]-v[b]; u=two.setdefault((names[l-1],"with others"),[0,0.,0.]); u[0]+=int(b.sum()); u[1]+=float((e**2).sum()); u[2]+=float(np.abs(e).sum())
        n=m&(o==0); s=V[q]; s[n]=v[n]; V[q]=s; o=o.copy(); o[n]=l; I[q]=o
print("nodes read by two lists, mean difference of the two answers:",{k[0]:(u[0],round(u[2]/u[0],4)) for k,u in two.items()})
good=(np.fromfile(N+"s.g.u8","u1").reshape(h,w)>=2); q=(8*um*1e-4)**2
if os.path.exists(N+"s.grit.u8"): good&=np.fromfile(N+"s.grit.u8","u1").reshape(h,w)==0
for l,n in enumerate(names,1):
    m=I==l; print("spill of",n,"over counted ground, cm2: unmoved %.2f; moved by a node down, up, right, left"%((m&~good).sum()*q),[round(float((np.roll(m,s,a)&~good).sum()*q),1) for a,s in ((0,1),(0,-1),(1,1),(1,-1))])
def cor(a,b): k=np.isfinite(a)&np.isfinite(b); a,b=a[k],b[k]; return len(a),np.corrcoef(a,b)[0,1] if len(a)>500 else np.nan
S=range(-4,5)
for i,j in [(i,i) for i in range(1,len(names)+1)]+list(itertools.combinations(range(1,len(names)+1),2)):
    out=[]
    for s in S:
        A,B=[],[]
        for ax in (0,1):
            for P,Q in ((i,j),(j,i)) if i!=j else ((i,j),):
                # node (r,c) of list P, its neighbour one step on along ax of list Q; Q's value taken s nodes along the border
                p0=np.s_[4:-5,4:-5]; a=I[p0]==P; nb=np.s_[5:-4,4:-5] if ax==0 else np.s_[4:-5,5:-4]; b=I[nb]==Q; k=a&b
                if i==j: k=k&(np.random.default_rng(1).random(k.shape)<.02)
                r,c=np.nonzero(k); r2,c2=(r+5,c+4+s) if ax==0 else (r+4+s,c+5); z=I[r2,c2]==Q; A.append(V[r+4,c+4][z]); B.append(V[r2,c2][z])
        out.append(cor(np.concatenate(A),np.concatenate(B)))
    if out[4][0]>500: r=[v[1] for v in out]; print(names[i-1],"to",names[j-1],out[4][0],"pairs; r by shift -4..4:",np.round(r,3).tolist(),"highest at",list(S)[int(np.nanargmax(r))])
