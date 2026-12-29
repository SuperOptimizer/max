"""p4pic.py OUT.pgm NAME..: the largest labelled sheet of every p4h box laid flat, a column a box, a row each for the hand labels (ink white, blank dark grey, not labelled black) and the ink maps ev/NAME (the maximum over |t| <= 2 voxels, as scored). In /root/ph1"""
import sys,numpy as np; sys.path.insert(0,"/root/ph/tools")
from p4h import *
O={l.split("\t")[0]:np.array(list(map(float,l.split("\t")[1:4]))) for l in open("/root/ph/data/p4h-boxes.tsv")}; T=np.arange(-2,2.001,.25); W=420; rows=[[] for _ in range(1+len(sys.argv[2:]))]
def sheet(p):   # the largest set of points connected through cells of 2 voxels
    c=np.floor(p/2).astype(np.int64); k,inv=np.unique(c@np.array([1<<40,1<<20,1]),return_inverse=True); inv=inv.ravel(); l=np.arange(len(k)); D=[np.array(d)@np.array([1<<40,1<<20,1]) for d in np.ndindex(3,3,3)]; D=[d-((1<<40)+(1<<20)+1) for d in D if d>0]
    E=[]
    for d in D:
        j=np.searchsorted(k,k+d).clip(0,len(k)-1); m=k[j]==k+d; E.append((np.nonzero(m)[0],j[m]))
    a=np.concatenate([e[0] for e in E]); b=np.concatenate([e[1] for e in E])
    while 1:
        n=l.copy(); np.minimum.at(n,a,l[b]); np.minimum.at(n,b,l[a]); n=n[n]
        if (n==l).all(): break
        l=n
    g=l[inv]; return g==np.bincount(g).argmax()
for k in range(4):
    pos,nrm,ink=surf(f"/root/p4h/b{k}/p4h-b{k}"); m=sheet(pos); pos,nrm,ink=pos[m],nrm[m],ink[m]; o=np.floor(O[f"b{k}"]).astype(int); q=O[f"b{k}"]+pos*R
    n=nrm.mean(0); n/=np.linalg.norm(n); u=np.array([1.,0,0]); u-=n*(u@n); u/=np.linalg.norm(u); v=np.cross(n,u); x=np.stack([pos@u,pos@v],1); x-=(x.min(0)+x.max(0))/2; x=np.floor(x*1.2+W/2).astype(int); ok=((x>=0)&(x<W)).all(1)
    def img(s):
        a=np.zeros((W,W),np.float32)-1; np.maximum.at(a,(x[ok,0],x[ok,1]),s[ok].astype(np.float32)); b=a.copy()
        for d in ((0,1),(1,0),(0,-1),(-1,0)): b=np.where(b<0,np.maximum(b,np.roll(a,d,(0,1))),b)
        return np.clip(np.where(b<0,0,b),0,255).astype(np.uint8)
    rows[0].append(img(np.where(ink,255,60))); lo=np.maximum(np.floor(q.min(0)).astype(int)-8,0); hi=np.ceil(q.max(0)).astype(int)+8
    for i,nm in enumerate(sys.argv[2:]):
        a=read("ev/"+nm,*lo,*(hi-lo)).astype(np.float32); rows[i+1].append(img(np.max([tri(a,q-lo+t*R*nrm) for t in T],0)))
    print("b%d: %d of %d points on the sheet shown"%(k,m.sum(),len(m)))
p=np.block(rows); open(sys.argv[1],"wb").write(b"P5\n%d %d\n255\n"%(p.shape[1],p.shape[0])+p.tobytes())
