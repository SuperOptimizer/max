"""p4edge.py FIRST X ..: Paris 4's held-out boxes with their native hand labels (p4pair.py's points; ev.sh's maps by name), does a net know where on a small piece the ink ends: AUC inside pieces of .6 and 1.2 mm that hold ink and blank (pairs of one piece only), beside the AUC in all; errors by pieces of 1.2 mm, 500 draws, paired with FIRST. In /root/ph1"""
import sys,numpy as np; sys.path.insert(0,"/root/ph/tools"); src=open("/root/maxg/tools/ph2/p4pair.py").read(); from p4h import *
SC=R; exec(src[src.index("O={l"):src.index("def hist")].split("; H={}")[0]); names=sys.argv[1:]; R_={}
def au(h): p,q=h[...,0,:].astype(float),h[...,1,:].astype(float); return (p*(np.cumsum(q,-1)-q/2)).sum(-1),p.sum(-1)*q.sum(-1)
def hist(v,g,n): return np.bincount(g*256+np.clip(v+.5,0,255).astype(int),minlength=n*256).reshape(n,256)
rg=np.random.default_rng(1); W=None
for nm in names:
    S,B=[],[]
    for k,(pos,nrm,ink) in enumerate(F):
        o=np.floor(O[f"b{k}"]).astype(int); q=O[f"b{k}"]+pos*SC; lo=np.maximum(np.floor(q.min(0)).astype(int)-8,0); hi=np.ceil(q.max(0)).astype(int)+8; a=read("ev/"+nm,*lo,*(hi-lo)).astype(np.float32); v=np.max([tri(a,q-lo+t*SC*nrm) for t in T],0)
        for L,s,n in ((S,64,6),(B,128,3)): g=((q-o)//s).astype(int).clip(0,n-1); g=(g[:,0]*n+g[:,1])*n+g[:,2]; L.append(np.stack([hist(v[ink],g[ink],n**3),hist(v[~ink],g[~ink],n**3)],1))
    S,B=np.concatenate(S),np.concatenate(B); big=np.concatenate([np.array([(z//2*3+y//2)*3+x//2 for z in range(6) for y in range(6) for x in range(6)])+27*k for k in range(4)]); G=len(B); W=np.concatenate([[np.bincount(rg.integers(0,G,G),minlength=G) for _ in range(500)],np.ones((1,G))]) if W is None else W
    a,b=au(np.tensordot(W,B,1)); r=[a/b]
    for H,to in ((B,np.arange(G)),(S,big)): a,b=au(H); ok=np.minimum(H[:,0].sum(1),H[:,1].sum(1))>=30; w=np.sqrt(b)*ok; u=np.where(ok,a/np.maximum(b,1),0); r.append((W@np.bincount(to,u*w,G))/(W@np.bincount(to,w,G)))
    R_[nm]=r; f=R_[names[0]]; print("P4EDGE %-8s "%nm+", ".join("%s %.3f"%(n,x[-1])+("" if nm==names[0] else " (%+.3f +- %.3f)"%(x[-1]-y[-1],(x-y)[:-1].std())) for n,x,y in zip(("in all","inside 1.2 mm","inside .6 mm"),r,f)),flush=True)
