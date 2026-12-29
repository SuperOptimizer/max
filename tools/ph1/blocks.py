"""blocks.py: the blocks of phase 1: shards of 1024^3 of the 4.8 um ink map (2048^3 of the 2.4 um scan), by papyrus from the scan's coarse level; clear of the held-out boxes by over 2.5 mm; spread over the scroll's length.
Writes blocks.txt: z y x of the shard, papyrus share, MB of ink. Then val: some of them kept for scoring, none of their neighbours trained on"""
import sys,json,numpy as np; sys.path.insert(0,"/root/n24/tools"); sys.path.insert(0,"/root/max/tools")
from zr import read
import os
p="/root/p4/ct/5"; m=json.load(open(p+"/zarr.json")) if os.path.exists(p+"/zarr.json") else json.load(open(p+"/.zarray")); sh=m["shape"]; print("coarse",sh)
v=read(p,0,0,0,*sh); f=64   # 2048 voxels of level 0 are 64 of level 5
sz=json.load(open("/root/ph1/inksz.json")); H=np.loadtxt("/root/lab/data/holdout-p4.tsv")*4
R=[]
for k,b in sz.items():
    z,y,x=map(int,k.split("/"))
    if b<=0: continue
    c=v[z*f:(z+1)*f,y*f:(y+1)*f,x*f:(x+1)*f]
    if c.shape!=(f,f,f): continue
    q=float((c>56).mean()); o=np.array([z,y,x])*2048
    g=np.maximum(np.maximum(H[:,:3]-(o+2048),o-H[:,3:]),0).max(1).min()
    R.append((z,y,x,q,b/1e6,g))
R=np.array(R); print(len(R),"shards; papyrus over .5:",(R[:,3]>.5).sum(),"over .7:",(R[:,3]>.7).sum())
A=R[(R[:,3]>.55)&(R[:,5]>1100)]; print("usable",len(A),"left out for the held-out boxes",((R[:,3]>.55)&(R[:,5]<=1100)).sum(),"mean MB of ink",A[:,4].mean())
rs=np.random.default_rng(5)
# scored blocks: four, far apart along the scroll; blocks touching them are not trained on
V=[]
for lo,hi in ((3,8),(12,17),(21,26),(29,33)):
    c=A[(A[:,0]>=lo)&(A[:,0]<hi)&(A[:,3]>.7)]; V.append(c[rs.integers(len(c))])
V=np.array(V); near=(np.abs(A[:,None,:3]-V[None,:,:3]).max(2)<=1).any(1); T=A[~near]; print("scored",V[:,:4].tolist(),"left to train on",len(T))
# an order in which every beginning is spread evenly along z: golden steps over the blocks sorted by z
T=T[np.lexsort((rs.random(len(T)),T[:,0]))]; o=np.argsort((np.arange(len(T))*.6180339887498949)%1); T=T[o]
np.savetxt("/root/ph1/val.txt",V,fmt="%d %d %d %.3f %.1f %.0f"); np.savetxt("/root/ph1/order.txt",T,fmt="%d %d %d %.3f %.1f %.0f"); print("first 200: z",np.histogram(T[:200,0],8)[0],"papyrus",T[:200,3].mean(),"ink GB",T[:200,4].sum()/1e3)
