"""falldist.py ALL.tsv SCANWORD PTS.npz START.npz NOW.npz [NAME]: how the gain of a run falls with the distance from taught ground in the same scroll: a judge's points (turnjudge.py's PTS; the nets' answers on the written side as ptspic.py wrote them, nowF_j) by their distance in 3D to the nearest voxel that holds a label in any volume the lists teach from on that scan (what was held out has no label there any more), START against NOW, against the 2D readers' marks. Neighbouring turns count: a column held out of a strip has taught turns some tenths of a mm away
Distances on blocks of 8 voxels. AUC, d' and its change, paired, errors by blocks of 512 voxels, 1,000 draws. Agreement with readers, not proof of ink; bins hold other ground, so the start's column says how hard each is. Reads only"""
import sys,os,numpy as np
from multiprocessing import Pool
from numcodecs import Zstd
from scipy import ndimage as nd
from statistics import NormalDist
al,scan,pf,f0,f1=sys.argv[1:6]; name=sys.argv[6] if len(sys.argv)>6 else pf; S=8; Z=np.load(pf); P=Z["P"].astype(float); rc=Z["rc"]; T=Z["turn"]; m=(Z["t"].astype(np.float32)-1)/254; m=np.clip((m-.276)/.484,0,1); m[Z["t"]==0]=-1
q=np.rint(rc*2-.5).astype(int); V=[]
for f in (f0,f1):
    z=np.load(f); v=np.zeros(len(P),np.uint8)
    for j in np.unique(T):
        s=T==j; lo=np.rint(z[f"rows_{j}"]*2).astype(int); a=q[s]-lo; im=z[f"nowF_{j}"]; ok=((a>=0)&(a<im.shape)).all(1); w=np.zeros(s.sum(),np.uint8); w[ok]=im[tuple(a[ok].T)]; v[s]=w
    V.append(v)
k=(m>=0)&((m>.5)|(m<=.05))&(V[0]>0)&(V[1]>0); P=P[k]; t=m[k]>.5; V=[v[k] for v in V]; r=np.random.default_rng(0); M=700; lo=np.maximum((np.floor(P.min(0)-M)//S*S).astype(int),0); hi=(np.ceil(P.max(0)+M)//S*S+S).astype(int); g=np.zeros((hi-lo)//S,bool); L={}
for l in open(al):
    c=l.rstrip("\n").split("\t")[-1].split()
    if len(c)>=20 and scan in c[4]: L.setdefault(c[7],np.array(c[8:20],float).reshape(3,4))
J=[]
for v,A in L.items():
    inv=np.linalg.inv(A[:,:3])
    for a in os.listdir(v):
        x=a.split(".")
        if len(x)!=3 or not all(y.isdigit() for y in x): continue
        o=np.array(x,int)*128; c=inv@((o+64)-A[:,3])
        if ((c>lo-90)&(c<hi+90)).all(): J.append((v+"/"+a,o,A,inv))
def one(j):
    f,o,A,inv=j; b=np.frombuffer(Zstd().decode(open(f,"rb").read()),np.uint8).reshape(16,8,16,8,16,8); h=((b>0)&(b!=2)).any((1,3,5)); k=np.argwhere(h)
    return np.floor((((o+k*8+3.5)-A[:,3])@inv.T-lo)/S).astype(np.int32)
with Pool(int(os.environ.get("JOBS","8"))) as e:
    for k in e.imap_unordered(one,J,chunksize=32): k=k[((k>=0)&(k<g.shape)).all(1)]; g[tuple(k.T)]=True
um=float(os.environ.get("UM","8.64")); d=nd.distance_transform_edt(~g)[tuple(np.floor((P-lo)/S).astype(int).T)]*S*um/1000
G=np.linspace(1e-4,1-1e-4,20001); Q=np.array([NormalDist().inv_cdf(x) for x in G])*2**.5; dp=lambda a: np.interp(a,G,Q)
def auc(p,o): p,o=p.astype(float),o.astype(float); return (p*(np.cumsum(o,-1)-o/2)).sum(-1)/np.maximum(p.sum(-1)*o.sum(-1),1)
print(f"== {name}: {len(P)} points, {len(L)} label volumes, distance to the nearest taught label in mm: median {np.median(d):.2f}, 90 % under {np.quantile(d,.9):.2f}, most {d.max():.2f}")
for a,b in ((0,.1),(.1,.3),(.3,.6),(.6,1.2),(1.2,2),(2,3),(3,4),(4,6),(6,99)):
    s=(d>=a)&(d<b)
    if (s&t).sum()<800 or (s&~t).sum()<800: continue
    b_=np.unique(np.floor(P[s]/512).astype(int)@np.array([1<<20,1<<10,1]),return_inverse=True)[1].ravel(); nb=b_.max()+1; w=np.stack([np.bincount(r.integers(0,nb,nb),minlength=nb) for _ in range(1000)]); X=[]
    for v in V: h=[np.bincount(b_[t[s]==e]*256+v[s][t[s]==e],minlength=nb*256).reshape(nb,256) for e in (True,False)]; X.append((auc(h[0].sum(0),h[1].sum(0)),auc(w@h[0],w@h[1])))
    y=dp(X[1][0])-dp(X[0][0]); e=np.nanstd(dp(X[1][1])-dp(X[0][1])); print(f"  {a:3.1f} to {b:4.1f} mm  points {s.sum():8d} blocks {nb:4d} ink {t[s].mean():.2f}  start {X[0][0]:.3f}  now {X[1][0]:.3f}  {X[1][0]-X[0][0]:+.3f} +- {np.nanstd(X[1][1]-X[0][1]):.3f}   gain in d' {y:+.2f} +- {e:.2f}")
