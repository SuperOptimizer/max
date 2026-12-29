"""carryface.py STRIPDIR LABEL.zarr Z0: how far along the strip's normal (d_row x d_col) the strip's own label lies: the papyrus' face on the core side as stripseg.py found it"""
import sys,os,numpy as np; from scipy import ndimage as nd
src=open(os.path.dirname(os.path.abspath(__file__))+"/carry.py").read(); i=src.index("from functools"); exec("import json,os\n"+src[i:src.index("W=[l.split()")])
B,V,Z=sys.argv[1],sys.argv[2],int(sys.argv[3]); X=np.load(B+"/geo/s.xyz.npy",mmap_mode="r"); G=np.load(B+"/geo/s.g.npy",mmap_mode="r"); H,L=G.shape; h=[]
C=np.asarray(X[::8,::40],"f4")*2-.5; q=np.argwhere((C[...,0]>Z)&(C[...,0]<Z+128)&(np.asarray(G[::8,::40])>=2)); q=q[np.random.default_rng(1).permutation(len(q))]; n=0; per=[]
for a,b in q[:4000]:
    r,c=a*8,b*40; x=np.asarray(X[max(r-8,0):r+9,max(c-8,0):c+9],"f4")*2-.5
    if x.shape!=(17,17,3) or not np.isfinite(x).all(): continue
    s=nd.gaussian_filter(x,(1.5,1.5,0)); m=np.cross(np.gradient(s,axis=1),np.gradient(s,axis=0))[4:13,4:13]; m/=np.linalg.norm(m,axis=-1,keepdims=True); P=x[4:13,4:13].reshape(-1,3).astype("f8"); N=m.reshape(-1,3); T=np.arange(-14,15); v=np.stack([sample(V,P+t*N) for t in T]); k=(v>0)&(v!=2)
    if k.any(): h.append(k.sum(1)); j=np.where(k,np.abs(T)[:,None],99).argmin(0)[k.any(0)]; per.append(np.median(T[j])); n+=1
    if n>=400: break
h=np.sum(h,0); print("places",n,"labelled cells by distance:",dict(zip(range(-14,15),h.tolist()))); print("nearest labelled voxel, by place: 5 25 50 75 95 %",np.percentile(per,[5,25,50,75,95]))
