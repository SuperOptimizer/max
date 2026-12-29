"""emptyc.py LIST WORD BOXES.json: which crops of a list, whose label volume's name holds WORD, reach into these boxes (the labels' voxels) and how many known voxels each has left there after a cut"""
import sys,json,numpy as np
sys.path[:0]=["/root/arm/long2","/root/ph2"]
from handens import look
from concurrent.futures import ProcessPoolExecutor
B=np.array(json.load(open(sys.argv[3])),float); L=[l.rstrip("\n") for l in open(sys.argv[1])]; X=[i for i,l in enumerate(L) if sys.argv[2] in l.split()[7]]
def one(i):
    t=L[i].split(); A=np.array(t[8:20],float).reshape(3,4); p=np.array(t[:3],float); d=float(t[3]); q=A[:,:3]@p+A[:,3]; e=A[:,:3]@(p+d)+A[:,3]; lo,hi=np.minimum(q,e),np.maximum(q,e)
    if not ((B[:,:3]<hi)&(B[:,3:]>lo)).all(1).any(): return i,-1
    um=float(t[6]); s=9.6/um; c=(d-1)/2+s*(np.arange(128)-63.5); g=np.stack(np.meshgrid(c,c,c,indexing="ij"),-1)+np.array(t[:3],int); x=look(t[7],g,A); return i,int(((x>0)&(x!=2)).sum())
with ProcessPoolExecutor(8) as e: R=list(e.map(one,X,chunksize=16))
h=[r for r in R if r[1]>=0]; print(sys.argv[1],len(X),"crops,",len(h),"reach into the boxes; known voxels left: none in",sum(r[1]==0 for r in h),", under 1500 in",sum(r[1]<1500 for r in h),"; lines with none:",[r[0]+1 for r in h if r[1]==0][:40])
