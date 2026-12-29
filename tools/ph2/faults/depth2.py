"""depth2.py: how a map should read a 3D net beside the sheet: the most or the mean over some layers (deep/, pts/; windows by lot), against the three teachers where all are sure; SHIFT layers: the surface that much too far to the written side"""
import glob,os,sys,numpy as np
S={"mean 1..5 (net3strip.py)":(1,5,0),"mean -1..3":(-1,3,0),"mean 0..2":(0,2,0),"mean -2..4":(-2,4,0),"mean -3..3":(-3,3,0),"most of 3-layer means, -1..3":(-1,3,1),"most of 3-layer means, -3..5":(-3,5,1),"most of 3-layer means, -6..6":(-6,6,1),"layer 1 alone":(1,1,0)}
G=np.random.default_rng(8); q0=[int(v) for v in sys.argv[1:]] or [0]
for n in ("n24","n96"):
    D=[]
    for f in sorted(glob.glob("deep/*.npz")):
        k=os.path.basename(f); d=np.load(f)
        if n not in d.files or k.rsplit(".",2)[1][0]!="R": continue
        z=np.load("pts/"+k); tb=(z['v3']<.28)&(z['v4']<.28)&(z['st']<.21); ti=(z['v3']>.70)&(z['v4']>.57)&(z['st']>.85); L=d[n][:,tb|ti].astype(np.float32); D.append((np.where(L>0,1/(1+np.exp(-(L-128)/16)),0),z["mm"][tb|ti].astype(float)**2,ti[tb|ti]))
    N=len(D); B=[G.integers(0,N,N) for _ in range(300)]; e=np.linspace(0,1,401)
    def st(X):
        b,i=X.sum(0); fa=1-np.cumsum(b)/b.sum(); hi=1-np.cumsum(i)/i.sum(); return [(i*(np.cumsum(b)-b/2)).sum()/(i.sum()*b.sum())]+[hi[np.argmax(fa<=r)] for r in (.01,.02,.04)]
    for q in q0:
        ref=None; print(f"{n}, {N} windows, the surface {q} layers off: AUC | ink found at 1, 2, 4 % of the blank | found at 2 % less that of mean 1..5, 5 to 95 % over windows")
        for t,s in S.items():
            X=[]
            for L,a,i in D:
                M=np.concatenate([L[:1],(L[:-2]+L[1:-1]+L[2:])/3,L[-1:]]) if s[2] else L; j=[min(max(v+7+q,0),14) for v in range(s[0],s[1]+1)]; v=M[j].max(0) if s[2] else M[j].mean(0); X.append((np.histogram(v[~i],e,weights=a[~i])[0],np.histogram(v[i],e,weights=a[i])[0]))
            X=np.array(X); ref=X if ref is None else ref; r=[st(X[j])[2]-st(ref[j])[2] for j in B[:100]]; print("  %-32s %.3f | %.3f %.3f %.3f | %+.3f (%+.3f to %+.3f)"%(t,*st(X),st(X)[2]-st(ref)[2],*np.percentile(r,(5,95))),flush=True)
