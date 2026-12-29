"""edge.py PREFIX: the 2.4 um net on the held-out p4h points by how far a point lies from its window's face, and what other ways of laying windows give. PREFIX-b0..b3: infer --raw's folders (windows of 256^3 cells every 128). The value of a point: the largest
within +-2 voxels along the normal, as p4f.py's. By distance: the score, ink and blank points over .5, and the same points read from the window in which they lie deepest. Then: each point from its deepest window, and the mean of all windows
(logits) it lies in by .1 mm at least (blending windows is allowed: infer --blend). In /root/ph2/run"""
import sys,numpy as np; sys.path.insert(0,"/root/max/tools")
from p4h import *
O={l.split("\t")[0]:np.array(list(map(float,l.split("\t")[1:4]))) for l in open("/root/max/data/p4h-boxes.tsv")}; T=np.arange(-2,2.001,.25); P=256; E=np.array([0,2,5,10,20,32,48,64,80,96,112,128]); Q=[]
for k in range(4):
    pos,nrm,ink=surf(f"/root/p4h/b{k}/p4h-b{k}"); s=np.random.default_rng(k).permutation(len(pos))[:60000]; pos,nrm,ink=pos[s],nrm[s],ink[s]; q=O[f"b{k}"]+pos*R; D=f"{sys.argv[1]}-b{k}"
    for l in open(D+"/windows.tsv"):
        w=l.split("\t"); o=np.array(w[3:6],float); d=np.minimum(q-o,P-1-(q-o)).min(1); i=np.nonzero(d>=4)[0]
        if not len(i): continue
        a=np.fromfile(D+"/%s.%s.%s.u8"%tuple(w[:3]),np.uint8).reshape((P,)*3).astype(np.float32); a=np.where(a>0,(a-128)/16,-8); v=np.max([tri(a,q[i]-o+t*R*nrm[i]) for t in T],0); Q.append(np.c_[np.full(len(i),k),i,d[i],v,ink[i]])
Q=np.concatenate(Q); u=(Q[:,0]*100000+Q[:,1]).astype(np.int64); o=np.lexsort((-Q[:,2],u)); Q,u=Q[o],u[o]; first=np.r_[True,u[1:]!=u[:-1]]; g=np.cumsum(first)-1; deep=Q[first,3]; y=Q[first,4]>0
def line(n,v,y,x=""): print("%-28s %8d points  score %.3f  ink over .5 %5.1f %%  blank %5.2f %%   %s"%(n,len(y),auc_ap(v,y)[0],100*(v[y]>0).mean(),100*(v[~y]>0).mean(),x))
for a,b in zip(E[:-1],E[1:]):
    m=(Q[:,2]>=a)&(Q[:,2]<b)
    if m.sum()>2000: line("%.2f to %.2f mm from the face"%(a*.0096,b*.0096),Q[m,3],Q[m,4]>0,"deepest window: %.3f, blank %.2f"%(auc_ap(deep[g[m]],Q[m,4]>0)[0],100*(deep[g[m]][Q[m,4]==0]>0).mean()))
line("each from its deepest window",deep,y); m=Q[:,2]>=10; n=np.bincount(g[m],minlength=g[-1]+1); s=np.bincount(g[m],Q[m,3],minlength=g[-1]+1); line("mean of its windows",(s/np.maximum(n,1))[n>0],y[n>0],"%.1f windows a point"%n[n>0].mean())
