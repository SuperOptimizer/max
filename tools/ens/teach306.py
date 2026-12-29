# teach306.py: what the teachers say at 0306B's hand labels (the voxels of all-pherc0306b-v3 within 4 voxels of the mesh that the three nets have read): the score of ink against blank papyrus by net, by order and for the plain mean
import sys,os,glob,numpy as np,tifffile
from numcodecs import Zstd
from scipy.spatial import cKDTree
from scipy.stats import rankdata
L=os.path.expanduser("~/labels/"); z=L+"set8/all-pherc0306b-v3.zarr"; V=[];T=[]
for f in glob.glob(z+"/*.*.*"):
    k=np.array([int(x) for x in os.path.basename(f).split(".")]); b=np.frombuffer(Zstd().decode(open(f,"rb").read()),np.uint8).reshape(128,128,128); i=np.argwhere((b==1)|(b>128)); V.append(i+k*128); T.append(b[tuple(i.T)]>128)
V=np.concatenate(V); T=np.concatenate(T); print("labelled voxels",len(V),"ink",T.mean())
d=L+"out/sheets/P306/s000/"; m=np.stack([tifffile.imread(d+c+".tif").astype(np.float32) for c in "zyx"],-1); ok=(m>0).all(-1); q=np.load(L+"out/maps3/P306/s000.npz"); H,W=q["v3"].shape; print("mesh",m.shape,"map",(H,W))
t=cKDTree(V[::50]); near=np.zeros(ok.shape,bool); near[ok]=t.query(m[ok],distance_upper_bound=60)[0]<60; print("nodes near",near.sum()); U=10; P=[];A=[]
for i,j in np.argwhere(near[:-1,:-1]&ok[:-1,:-1]&ok[1:,:-1]&ok[:-1,1:]&ok[1:,1:]):
    a,b=np.meshgrid((np.arange(U)+.5)/U,(np.arange(U)+.5)/U,indexing="ij"); a=a[...,None]; b=b[...,None]; P.append((m[i,j]*(1-a)*(1-b)+m[i+1,j]*a*(1-b)+m[i,j+1]*(1-a)*b+m[i+1,j+1]*a*b).reshape(-1,3)); A.append(np.stack([(i+a[...,0]).ravel(),(j+b[...,0]).ravel()],-1))
P=np.concatenate(P); A=np.concatenate(A); e,i=cKDTree(P).query(V,distance_upper_bound=4,workers=6); g=e<4; print("labelled voxels by the mesh",g.sum(),"ink",T[g].mean() if g.any() else 0)
a=A[i[g]]; y=np.minimum((a[:,0]*H/m.shape[0]).astype(int),H-1); x=np.minimum((a[:,1]*W/m.shape[1]).astype(int),W-1); t=T[g]
def auc(s,t): r=rankdata(s); n=t.sum(); return (r[t].sum()-n*(n+1)/2)/(n*(len(t)-n))
for o in ("","r"):
    v=[q[k+o][y,x].astype(float) for k in ("v3","v4","st")]; h=np.all([w>0 for w in v],0); print("reverse" if o else "forward","known",h.mean(),*["%s %.3f"%(n,auc(w[h],t[h])) for n,w in zip(("V3","V4","Studio","mean"),v+[sum(v)])],"mean p on ink %.3f, on blank %.3f"%((sum(v)[h&t].mean()/3-1)/254,(sum(v)[h&~t].mean()/3-1)/254))
