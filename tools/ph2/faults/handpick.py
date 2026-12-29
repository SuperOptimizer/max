"""handpick.py N SET..: windows of 2.46 mm where most hand-labelled ground lies on the inked sheets (K01.. in windows.tsv), so that enough of the ground where nets and teachers part can be held against a hand label.
A node counts by its area; ground the hand calls blank and all three teachers call blank counts as well as ground it calls ink and all three call ink. What our own nets say is not looked at. Greedy: the fullest window first, none within a window of another one; held-out boxes and the reserved bar as in faults.py pick"""
import sys,os,re,glob,collections,numpy as np,scipy.ndimage as ndi
import faults as Fa
from concurrent.futures import ProcessPoolExecutor
def one(a):
    s,k=a; s0=s.split(".")[0]; p,at=Fa.sheet(s,k); m=Fa.near(s,k,at,p.shape[:2]); ok=np.isfinite(p).all(-1)&np.isfinite(m).all(-1)
    if ok.sum()<20: return None
    have=np.array([[int(v) for v in f.split(".")] for f in os.listdir(Fa.LB+Fa.HAND[s0]) if f[0].isdigit()]); c=np.floor(np.nan_to_num(m)/128).astype(int); ok&=np.isin((c[...,0]*4096+c[...,1])*4096+c[...,2],(have[:,0]*4096+have[:,1])*4096+have[:,2])   # (only where the label has a chunk)
    if ok.sum()<20: return None
    g=np.cross(np.gradient(np.nan_to_num(m),axis=0),np.gradient(np.nan_to_num(m),axis=1)); g/=np.maximum(np.linalg.norm(g,axis=-1,keepdims=True),1e-9); ij=np.argwhere(ok); q=m[ok]; n=g[ok]; h=np.zeros(len(q),np.uint8); b=np.floor(q/96).astype(int); u,inv=np.unique(b,axis=0,return_inverse=True); inv=inv.ravel(); od=np.argsort(inv,kind="stable"); cut=np.searchsorted(inv[od],np.arange(len(u)+1))
    for t,c in enumerate(u):
        w=od[cut[t]:cut[t+1]]; L=Fa.zread(Fa.LB+Fa.HAND[s0],c*96-7,(110,)*3)
        if not L.any(): continue
        A=np.zeros(len(w),bool); B=A.copy()
        for d in range(-6,7): x=np.clip(np.rint(q[w]+n[w]*d-(c*96-7)).astype(int),0,109); v=L[x[:,0],x[:,1],x[:,2]]; A|=v>127; B|=(v==1)|((v>2)&(v<14))
        h[w]=np.where(A,2,np.where(B,1,0))
    if not h.any(): return None
    px=at[5]; y,x=((at[3]+ij[:,0])*px),((at[4]+ij[:,1])*px); T=[]
    with np.load(f"{Fa.MP}{s0}/{k}.npz") as z:
        for t in ("v3","v4","st"): M=z[t+("" if s0 in Fa.FWD else "r")]; r=ndi.uniform_filter((M>0).astype(np.float32),5); v=ndi.uniform_filter(np.where(M>0,(M.astype(np.float32)-1)/254,0),5)/np.maximum(r,1e-3); v[r<.9]=np.nan; T.append(ndi.map_coordinates(v,[y,x],order=0,mode="constant",cval=np.nan))
    v3,v4,st=T; tb=(v3<.28)&(v4<.28)&(st<.21); ti=(v3>.70)&(v4>.57)&(st>.85); w=(h>0)&(tb|ti); return p[ok][w],h[w],tb[w],np.full(w.sum(),at[6])
if __name__=="__main__":
    N=int(sys.argv[1]); S=Fa.scans(); B=Fa.boxes(); from reserved import table; T=table(Fa.I+"max/data/reserved.tsv"); old=Fa.rows(); F=open("windows.tsv","a",newline="\n")
    for s in sys.argv[2:]:
        scan,um,lab,A=S[s]; fine=um<4; us=4*um if fine else um; h=104*9.6/us; hw=128*9.6/us; bar=T[re.search(r"/(20\d{12})-",scan)[1]][1]
        with ProcessPoolExecutor(4) as e: R=[r for r in e.map(one,[(s,os.path.basename(f)[:-4]) for f in sorted(glob.glob(Fa.EB+s+"/s*.npz"))]) if r]
        if not R: print(s,"no hand label on its sheets"); continue
        P,H,TB=(np.concatenate([r[i] for r in R]) for i in range(3)); a=np.concatenate([r[3] for r in R])*us/1000; a=a*a
        print(f"{s}: hand label known where all teachers are sure: blank by the teachers {a[TB].sum():.0f} mm2 ({a[TB&(H==1)].sum()/a[TB].sum():.3f} blank by hand), ink {a[~TB].sum():.0f} mm2 ({a[~TB&(H==2)].sum()/max(a[~TB].sum(),1e-9):.3f} ink by hand)",flush=True)
        C=[np.array(o[4:7],float) for o in old if o[1]==s]; free=np.ones(len(P),bool); W=a.copy(); W[~TB]*=a[TB].sum()/max(a[~TB].sum(),1e-9); got=0; bad=np.zeros(len(P),bool); G=np.random.default_rng([27,*s.encode()])
        for c in C: free&=~(np.abs(P-c)<h).all(1)
        while got<N and free.sum()>20:
            q=G.choice(np.flatnonzero(free&~bad),min(400,int((free&~bad).sum())),replace=False) if (free&~bad).any() else []
            if not len(q): break
            v=[W[free&(np.abs(P-P[i])<h).all(1)].sum() for i in q]; i=q[int(np.argmax(v))]; c=P[i]; lo,hi=(c-hw)*(4 if fine else 1),(c+hw)*(4 if fine else 1)
            if Fa.held(scan,um,lo,hi,B) or (bar is not None and hi[0]>=bar) or any((np.abs(c-x)<hw).all() for x in C): bad|=(np.abs(P-c)<4).all(1); continue
            if max(v)<.3: break
            got+=1; C.append(c); free&=~(np.abs(P-c)<h).all(1); F.write("\t".join([f"K{got:03d}",s,scan,"%.3f"%um,*("%.1f"%x for x in c)])+"\n"); F.flush()
        print(f"   {got} windows, they hold {a[~free&TB].sum():.0f} of the {a[TB].sum():.0f} mm2 blank and {a[~free&~TB].sum():.0f} of the {a[~TB].sum():.0f} mm2 ink",flush=True)
