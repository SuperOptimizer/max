"""p4f.py NAME=ZARR ...: the held-out p4h boxes of Paris 4 on the scan's 9.6 um grid: order of ink and blank points (AUC; the largest value within +-2 voxels along the normal), by box; ink and blank points over .5, in %;
of the air in the boxes (scan's grey 1 to 56) the share over .5, in %, and of papyrus. ct: the scan's own brightness"""
import sys,numpy as np; sys.path.insert(0,"/root/ph/tools")
from p4h import *
O={l.split("\t")[0]:np.array(list(map(float,l.split("\t")[1:4]))) for l in open("/root/ph/data/p4h-boxes.tsv")}; T=np.arange(-2,2.001,.25); F=[surf(f"/root/p4h/b{k}/p4h-b{k}") for k in range(4)]; y=np.concatenate([f[2] for f in F]); CT="/root/p4/ct/2"
print("%-16s %6s  %6s %6s %6s %6s  ink>.5 blank>.5  air>.5 papyrus>.5"%("","all","b0","b1","b2","b3"))
C=[read(CT,*np.floor(O[f"b{k}"]).astype(int),319,319,319) for k in range(4)]
for sp in ["ct="+CT]+sys.argv[1:]:
    nm,p=sp.split("=",1); M=[]; A=np.zeros(4)
    for k,(pos,nrm,ink) in enumerate(F):
        q=O[f"b{k}"]+pos*R; lo=np.maximum(np.floor(q.min(0)).astype(int)-8,0); hi=np.ceil(q.max(0)).astype(int)+8; a=read(p,*lo,*(hi-lo)).astype(np.float32)
        M.append(np.max([tri(a,q-lo+t*R*nrm) for t in T],0)); b=read(p,*np.floor(O[f"b{k}"]).astype(int),319,319,319); c=C[k]; air=(c>0)&(c<=56); A+=[(b[air]>127).sum(),air.sum(),(b[c>56]>127).sum(),(c>56).sum()]
    v=np.concatenate(M); u=auc_ap(v,y)[0]; s=[auc_ap(m,f[2])[0] for m,f in zip(M,F)]
    print("%-16s %6.3f  %6.3f %6.3f %6.3f %6.3f  %5.1f  %5.1f   %6.2f  %6.2f"%(nm,u,*s,100*(v[y]>127).mean(),100*(v[~y]>127).mean(),100*A[0]/A[1],100*A[2]/A[3]),flush=True)
