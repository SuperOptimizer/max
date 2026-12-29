"""strokejudge.py KIND ..: does a net draw strokes or only dark ground in the right region (28 December: agreement of .94 and no letter to be read)
  pts NAME PTS.npz READERS_PREFIX NET=OUT.npy ..   a judge's places (toppts.py, 4.8 mm wide, points 37 um apart), the target the mean of V3, V4 and Studio, the ceiling one reader against the other two
  pic NAME PIC.npz TARGET_KEY UM NET=KEY|FILE.npz@KEY ..   pictures of one place (ptspic.py's), the target one of them
Four figures a net, first in all and then for structure alone: AUC in all (ink over .5 of the stretched target, blank to .05); the share of the target's ink found where 5 % of its blank is marked (is the answer too weak inside a stroke?); AUC inside windows of 2.4 mm that hold both (pairs of points of one window only: dark ground in the right region brings nothing); r, the correlation of the two maps after each has lost what is broader than 1.75 mm (less its own blur of that full width, masked) and finer than .15 mm, the net's greys first given the target's distribution by rank; and r by width of structure: .15-.4, .4-.8, .8-1.75, 1.75-4 mm. Errors by places (or squares of 4.8 mm), 300 draws, each net paired with the first (FIRST: another). PAIR=1: one line for a rule"""
import sys,os,numpy as np
from scipy import ndimage as nd
KIND,NAME=sys.argv[1:3]; WID=(.15,.4,.8,1.75,4.); LO,HI=.276,.760
def auc(H): A,K=H[...,1,:],H[...,0,:]; return (A*(np.cumsum(K,-1)-K/2)).sum(-1),A.sum(-1)*K.sum(-1)
def blur(x,m,w,px):
    s=w/2.355/px; ax=(-2,-1); a=nd.gaussian_filter(np.where(m,x,0).astype("f4"),(0,s,s) if x.ndim==3 else s,mode="constant",truncate=3); b=nd.gaussian_filter(m.astype("f4"),(0,s,s) if x.ndim==3 else s,mode="constant",truncate=3); return a/np.maximum(b,1e-3)
def rank(y,t): o=np.argsort(y,kind="stable"); r=np.empty(len(y)); r[o]=np.sort(t); u,i=np.unique(y,return_inverse=True); return (np.bincount(i,r)/np.bincount(i))[i]
def judge(T,Y,M,px,names,lo=LO,hi=HI,first=None):
    """T target (tiles x n x n, 0 to 1), Y nets' answers (0 to 255), M points that count; a tile is a place"""
    first=first or os.environ.get("FIRST",names[0]); G=len(T); n=T.shape[-1]; k=int(round(2.4/px)); w=[(a,b) for a in range(0,n-k//2,k) for b in range(0,n-k//2,k)]; t=(T-lo)/(hi-lo); ink=(t>.5)&M; bl=(t<=.05)&M; rg=np.random.default_rng(1); D=np.array([np.bincount(rg.integers(0,G,G),minlength=G) for _ in range(300)]+[np.ones(G)],float); R={}
    F=lambda x: [blur(x,M,v,px) for v in WID]
    ft=F(T); bt=[ft[0]-ft[3]]+[ft[i]-ft[i+1] for i in range(4)]
    for nm,y in zip(names,Y):
        H=np.zeros((G,2,256)); W=np.zeros((G,2))
        for g in range(G):
            for c,s in enumerate((bl[g],ink[g])): H[g,c]=np.bincount(y[g][s],minlength=256)
            for a,b in w:
                q=slice(a,a+k),slice(b,b+k); h=np.stack([np.bincount(y[g][q][s[g][q]],minlength=256) for s in (bl,ink)]).astype(float)
                if h.sum(1).min()>=30: v=auc(h); W[g]+=(v[0]/v[1]*np.sqrt(v[1]),np.sqrt(v[1]))
        q=np.tensordot(D,H,1); v=auc(q); A=v[0]/v[1]; w2=D@W; I=w2[:,0]/w2[:,1]; z=np.zeros_like(T); z[M]=rank(y[M],T[M]); fz=F(z); bz=[fz[0]-fz[3]]+[fz[i]-fz[i+1] for i in range(4)]; C=[]
        for p,o in zip(bt,bz): S=np.array([[(p[g][M[g]]*o[g][M[g]]).sum(),(p[g][M[g]]**2).sum(),(o[g][M[g]]**2).sum()] for g in range(G)]); e=D@S; C.append(e[:,0]/np.sqrt(e[:,1]*e[:,2]))
        kq,iq=(q[:,j]/q[:,j].sum(-1,keepdims=True) for j in (0,1)); ck,ci=(np.cumsum(v[:,::-1],-1) for v in (kq,iq)); j=(ck<=.05).sum(-1); pk=lambda v,j: np.where(j>0,v[np.arange(len(v)),np.maximum(j-1,0)],0); a,b=pk(ck,j),pk(ck,j+1); U=pk(ci,j)+(pk(ci,j+1)-pk(ci,j))*(.05-a)/np.maximum(b-a,1e-12); R[nm]=np.array([A,I,*C,U])
    if "PAIR" in os.environ and names[0][:4]!="one:":   # (for a rule: the last net less the first, r and AUC in windows)
        a,b=R[names[-1]],R[first]; print("STROKE %s: %s less %s r %+.4f +- %.4f, windows %+.4f +- %.4f, ink at 5 %% %+.3f +- %.3f"%(NAME,names[-1],first,a[2,-1]-b[2,-1],(a[2,:-1]-b[2,:-1]).std(),a[1,-1]-b[1,-1],(a[1,:-1]-b[1,:-1]).std(),a[7,-1]-b[7,-1],(a[7,:-1]-b[7,:-1]).std())); return
    print(f"{NAME}: {G} places, {M.sum()*(px/10)**2:.1f} cm2, ink {ink.sum()/(ink|bl).sum():.3f} of what counts, windows that hold both in {(W[:,1]>0).sum()} places"); print("  %-12s %-13s %-13s %-13s %-14s | r by width, mm: .15-.4  .4-.8  .8-1.75  1.75-4"%("","AUC in all","AUC in 2.4 mm","r under 1.75","ink at 5 %"))
    for nm in names: v=R[nm]; print("  %-12s "%nm+" ".join("%.3f +- %.3f"%(v[i,-1],v[i,:-1].std()) for i in (0,1,2,7))+" | "+"  ".join("%.2f"%v[i,-1] for i in range(3,7))+(f"   less {first} "+", ".join("%+.3f +- %.3f"%(v[i,-1]-R[first][i,-1],(v[i,:-1]-R[first][i,:-1]).std()) for i in (0,1,2,7)) if first in R and nm!=first and not nm.startswith("one") else ""))
def tiles(rc,V,n=128):   # points of a place (64 nodes) as a picture of 128 x 128
    b,g=np.unique(rc//64,axis=0,return_inverse=True); g=g.ravel(); y,x=(np.floor((rc%64)*2).astype(int)).T; O=[]
    for v in V: o=np.zeros((len(b),n,n),v.dtype); o[g,y,x]=v; O.append(o)
    return O
def said(Y):   # a net's 0 where another net of the same line says something is an answer, not a hole: a map leaves a chunk that is 0 all over out of the file, and nets taught on dense labels say 0 over whole chunks (29 December: 19 % of PHerc0257's points for x1, 97 % of them blank to the readers)
    u=np.any([y>0 for y in Y],0); return [np.where(u,np.maximum(y,1),0).astype(y.dtype) for y in Y]
if KIND=="pts":
    Z=np.load(sys.argv[3]); R=[np.load(f"{sys.argv[4]}-{n}.npy") for n in ("v3","v4","st")] if sys.argv[4]!="-" else [Z["t"]]*3; N=[a.split("=") for a in sys.argv[5:]]; Y=[np.load(f) for _,f in N]; Q=tiles(Z["rc"],R+Y); R,Y=Q[:3],said(Q[3:]); M=np.all([q>0 for q in R+Y],0); g=M.mean((1,2))>.2; R=[r[g] for r in R]; Y=[y[g] for y in Y]; M=M[g]
    T=np.mean([(r.astype("f4")-1)/254 for r in R],0); px=64*8*float(os.environ.get("UM","9.362"))*1e-3/128; judge(T,Y,M,px,[n for n,_ in N])
    if "PAIR" in os.environ or sys.argv[4]=="-": sys.exit()   # (-: only the readers' mean is at hand, the label itself)
    for j,n in enumerate(("V3","V4","Studio")): judge(np.mean([(R[i].astype("f4")-1)/254 for i in range(3) if i!=j],0),[R[j]]+Y[-1:],M,px,["one: "+n,N[-1][0]])
else:
    Z=np.load(sys.argv[3]); um=float(sys.argv[5])*1e-3; N=[a.split("=") for a in sys.argv[6:]]; T=Z[sys.argv[4]]; Y=[(np.load(k.rsplit("@",1)[0])[k.rsplit("@",1)[1]] if "@" in k else Z[k]) for _,k in N]; n=int(round(4.8/um)); h,w=(s//n for s in T.shape); cut=lambda v: v[:h*n,:w*n].reshape(h,n,w,n).swapaxes(1,2).reshape(-1,n,n); Y=said(Y); M=np.all([cut(v)>0 for v in [T]+Y],0); g=M.mean((1,2))>.2; judge(((cut(T).astype("f4")-1)/254)[g],[cut(y)[g] for y in Y],M[g],um,[k for k,_ in N])
