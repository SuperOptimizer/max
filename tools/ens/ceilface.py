"""ceilface.py PIXELS.npz [r]: where the net trails the readers, by what the scan shows round the surface that the readers are given (ceilflat.py's SAVE=PIXELS.npz; r: the layers reversed are the written side): (1) how far the written face lies from that surface, (2) how much air lies before the face until the next sheet (pressed or free), (3) the step of grey at the face. Profile: the scan along the normal, -40 to +40 voxels, averaged over some 5 x 5 pixels of the sheet
Face: the steepest rise from air to papyrus within 8 voxels of the surface, seen from the written side; gap: voxels from there outwards until the grey is back at papyrus. Quarters of the pixels; score of the readers' mean and of the net (ink above blank) in each, errors by blocks of 512 voxels, 1,000 draws. Reading only"""
import sys,os,subprocess,tempfile,numpy as np
from scipy import ndimage as nd
f=sys.argv[1]; q=np.load(f,allow_pickle=False); at,n,w=q["at"],q["normal"],q["window"]; t=q["ink"]; b=q["block"]; rd=q["readersr" if "r" in sys.argv[2:] else "readers"]; o=q["ours"]; D=np.arange(-40,41); P=np.zeros((len(t),81),np.float32)
for k in np.unique(w):
    s=np.flatnonzero(w==k); lo=np.floor(at[s].min(0)-46).astype(int); hi=np.ceil(at[s].max(0)+47).astype(int); g=tempfile.mktemp(dir="/dev/shm"); r=subprocess.run(["/root/maxg/out/box",str(q["scan"][k]),*map(str,lo),*map(str,hi-lo),g],env=dict(os.environ,BOX_HOLES="1"),capture_output=True)
    if r.returncode or not os.path.exists(g): print("no scan for window",k,r.stderr[-200:]); continue
    G=np.fromfile(g,np.uint8).reshape(hi-lo).astype(np.float32); os.remove(g)
    for j,d in enumerate(D): P[s,j]=nd.map_coordinates(G,(at[s]+d*n[s]-lo).T,order=1,mode="nearest")
y,x=q["y"]-q["y"].min(),q["x"]-q["x"].min(); M=np.zeros((y.max()+1,x.max()+1),np.float32); M[y,x]=1; W=np.maximum(nd.uniform_filter(M,5),1e-6)
for j in range(81): A=np.zeros_like(M); A[y,x]=P[:,j]; P[:,j]=(nd.uniform_filter(A,5)/W)[y,x]
if np.median(P[:,20:40])>np.median(P[:,41:61]) and "asis" not in sys.argv: print("note: more grey before the surface than behind it")
v=P[P>0]; h=np.bincount(v.astype(int),minlength=256).astype(float); c=np.cumsum(h); m=np.cumsum(h*np.arange(256)); ot=((m[-1]*c/c[-1]-m)**2/np.maximum(c*(c[-1]-c),1)).argmax(); print("pixels",len(t),"air/papyrus cut",ot,"median profile, every 4th voxel:"," ".join(f"{a:.0f}" for a in np.median(P,0)[::4]))
S=nd.uniform_filter1d(P,3,axis=1); rise=np.full(P.shape,-1e3,np.float32); rise[:,3:-3]=S[:,5:-1]-S[:,1:-5]; j=32+rise[:,32:49].argmax(1); face=j-40.; step=rise[np.arange(len(t)),j]; B=P>ot; gap=np.zeros(len(t))
run=np.ones(len(t),bool)
for d in range(3,41): i=np.maximum(j-d,0); run&=~B[np.arange(len(t)),i]&(j-d>=0); gap+=run
gap+=2
def auc(h1,h0): p,q=h1.astype(float),h0.astype(float); return (p*(np.cumsum(q,-1)-q/2)).sum(-1)/np.maximum(p.sum(-1)*q.sum(-1),1)
nb=b.max()+1; R=np.random.default_rng(1); wt=np.stack([np.bincount(R.integers(0,nb,nb),minlength=nb) for _ in range(1000)])
def line(name,s):
    if (s&t).sum()<300 or (s&~t).sum()<300: print(f"  {name:34s} too few"); return
    X=[]
    for v in (rd,o): c=np.clip(v*4,0,1023).astype(int); h=[np.bincount(b[s&(t==e)]*1024+c[s&(t==e)],minlength=nb*1024).reshape(nb,1024) for e in (True,False)]; X.append((auc(h[0].sum(0),h[1].sum(0)),auc(wt@h[0],wt@h[1])))
    print(f"  {name:34s} pixels {s.mean():.2f} ink {t[s].mean():.2f}  readers {X[0][0]:.3f}+-{X[0][1].std():.3f}  ours {X[1][0]:.3f}+-{X[1][1].std():.3f}  readers less ours {X[0][0]-X[1][0]:+.3f}+-{(X[0][1]-X[1][1]).std():.3f}")
line("all",np.ones(len(t),bool))
for nm,v,cuts in (("face from the surface, voxels",np.abs(face),(0,1,2,4,99)),("face, signed (- = outwards)",face,(-9,-3.5,-.5,.5,3.5,9)),("air before the face, voxels",gap,(0,5,10,20,99)),("step of grey at the face",step,tuple(np.quantile(step,[0,.25,.5,.75,1])+np.array([0,0,0,0,1])))):
    print(nm)
    for lo,hi in zip(cuts,cuts[1:]): line(f"{lo:.0f} to under {hi:.0f}",(v>=lo)&(v<hi))
