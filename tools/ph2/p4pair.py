"""p4pair.py BASE X: two ink maps (ev.sh's, by name) on the held-out p4h boxes, side by side: score, ink and blank points over .5, air over .5; X less BASE with errors paired by pieces of 64^3 voxels (.6 mm; 2,000 draws). In /root/ph1"""
import sys,numpy as np; sys.path.insert(0,"/root/ph/tools")
from p4h import *
SC=R   # voxels of 9.6 um in one of the surfaces'
O={l.split("\t")[0]:np.array(list(map(float,l.split("\t")[1:4]))) for l in open("/root/ph/data/p4h-boxes.tsv")}; T=np.arange(-2,2.001,.25); F=[surf(f"/root/p4h/b{k}/p4h-b{k}") for k in range(4)]; H={}
def hist(v,g,n): return np.bincount(g*256+np.clip(v+.5,0,255).astype(int),minlength=n*256).reshape(n,256)
def auc(p,q): p,q=p.astype(float),q.astype(float); return (p*(np.cumsum(q,-1)-q/2)).sum(-1)/np.maximum(p.sum(-1)*q.sum(-1),1)
for nm in sys.argv[1:3]:
    L=[]
    for k,(pos,nrm,ink) in enumerate(F):
        o=np.floor(O[f"b{k}"]).astype(int); q=O[f"b{k}"]+pos*SC; lo=np.maximum(np.floor(q.min(0)).astype(int)-8,0); hi=np.ceil(q.max(0)).astype(int)+8; a=read("ev/"+nm,*lo,*(hi-lo)).astype(np.float32)
        v=np.max([tri(a,q-lo+t*SC*nrm) for t in T],0); g=((q-o)//64).astype(int).clip(0,5); g=g[:,0]*36+g[:,1]*6+g[:,2]; b=read("ev/"+nm,*o,319,319,319); c=read("/root/p4/ct/2",*o,319,319,319); air=(c>0)&(c<=56); w=np.stack(np.nonzero(air))//64
        L.append(np.stack([hist(v[ink],g[ink],216),hist(v[~ink],g[~ink],216),hist(b[air],w[0]*36+w[1]*6+w[2],216)],1))
    H[nm]=np.concatenate(L)
A,B=(H[n] for n in sys.argv[1:3]); use=(A.sum((1,2))>0); A,B=A[use],B[use]; r=np.random.default_rng(1); G=len(A); W=np.stack([np.bincount(r.integers(0,G,G),minlength=G) for _ in range(2000)])
def fig(h): ov=lambda k: 100*h[...,k,128:].sum(-1)/np.maximum(h[...,k,:].sum(-1),1); return dict(score=auc(h[...,0,:],h[...,1,:]),ink=ov(0),blank=ov(1),air=ov(2))
a,b,wa,wb=fig(A.sum(0)),fig(B.sum(0)),fig(np.tensordot(W,A,1)),fig(np.tensordot(W,B,1))
for k in a: print("%-6s %8.4f %8.4f  %+.4f +- %.4f"%(k,a[k],b[k],b[k]-a[k],(wb[k]-wa[k]).std()))
