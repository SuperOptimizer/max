"""the shift that is left after the team's transforms, as one smooth field for each scan: thin plate (kernel r) with smoothing over the matched places (reg2.py), its stiffness chosen by leaving whole windows out.
field.py 137|1.129 REG.tsv OUT.npz: figures and the field; F=Field(OUT.npz); F.to(p) from the 78 keV scan's voxels to the other's, F.back(q) the other way"""
import sys,os,numpy as np; H=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,H); from two import S
def fit(x,s,l):
    n=len(x); K=np.linalg.norm(x[:,None]-x[None],axis=2); P=np.c_[np.ones(n),x]; M=np.zeros((n+4,n+4)); M[:n,:n]=-K+l*np.eye(n); M[:n,n:]=P; M[n:,:n]=P.T; w=np.linalg.solve(M,np.r_[s,np.zeros((4,3))]); return w
def ev(x,w,q): return np.concatenate([-np.linalg.norm(q[i:i+4096,None]-x[None],axis=2)@w[:-4]+np.c_[np.ones(len(q[i:i+4096])),q[i:i+4096]]@w[-4:] for i in range(0,len(q),4096)])
class Field:
    def __init__(s,f): z=np.load(f); s.x,s.w,s.k=z["x"],z["w"],str(z["k"]); s.t,s.f=S[s.k][:2]
    def sh(s,p): return ev(s.x,s.w,np.asarray(p,float)/4096)/2.4   # voxels of 2.4 um
    def to(s,p): p=np.asarray(p,float); return s.t(p+s.sh(p))
    def back(s,q):
        a=s.f(q); b=a-s.sh(a); return a-s.sh(b)
if __name__=="__main__":
    k,f,out=sys.argv[1:4]; R=np.loadtxt(f); W,C,r2,r0,s,pap=R[:,0],R[:,2:5],R[:,5],R[:,6],R[:,7:10],R[:,10]
    print(f"{k}: {len(R)} places in {len(np.unique(W))} windows; papyrus in half the cube or more at {(pap>=.5).sum()}; r at 2.4 um: median {np.median(r0):.2f}, under .5 at {(r0<=.5).sum()}; at 9.6 um: median {np.median(r2):.2f}")
    print("the transform alone is off by (um): median %.1f, nine in ten under %.1f, most %.1f; mean z y x %s"%(*np.percentile(np.linalg.norm(s[r0>.5],axis=1),(50,90,100)),s[r0>.5].mean(0).round(1)))
    g=r0>.5; ok=0; n=0; D=[]
    for w in np.unique(W):
        i=(W==w)&g
        if i.sum()<5: print(f"  window {int(w)}: {int(i.sum())} places match, not judged; papyrus {pap[W==w].mean():.2f}"); continue
        d=np.linalg.norm(s[i]-np.median(s[i],0),axis=1); D+=list(d); n+=1; ok+=np.median(d)<=4.8 and np.mean(d<=9.6)>=.75
    print(f"one shift a window: {ok} of {n} windows lie well (their matches' median distance under 4.8 um, three in four under 9.6); all matches: median {np.median(D):.1f} um, nine in ten under {np.percentile(D,90):.1f}, over 4.8 um {np.mean(np.array(D)>4.8):.2f}")
    x,y,w=C[g]/4096,s[g],W[g]; fold=np.unique(w,return_inverse=True)[1]%10; best=None
    for l in (0.01,.03,.1,.3,1,3,10):
        e=np.concatenate([np.linalg.norm(ev(x[fold!=i],fit(x[fold!=i],y[fold!=i],l),x[fold==i])-y[fold==i],axis=1) for i in range(10)]); print(f"  field, windows left out, stiffness {l}: median {np.median(e):.2f} um, nine in ten under {np.percentile(e,90):.1f}, over 4.8 um {np.mean(e>4.8):.3f}")
        if best is None or np.median(e)<best[0]: best=(np.median(e),l)
    q=fit(x,y,best[1]); e=np.linalg.norm(ev(x,q,x)-y,axis=1); q=fit(x[e<15],y[e<15],best[1]); e=np.linalg.norm(ev(x[e<15],q,x)-y,axis=1); print(f"stiffness {best[1]}: at the places themselves median {np.median(e):.2f}, nine in ten under {np.percentile(e,90):.1f} um"); keep=np.linalg.norm(ev(x,fit(x,y,best[1]),x)-y,axis=1)<15; np.savez(out,x=x[keep],w=q,k=k)
    F=Field(out); p=C[::7]; print("there and back: %.3f voxels at the most"%np.abs(F.back(F.to(p))-p).max())
