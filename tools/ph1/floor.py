"""floor.py CKPT [LR (1e-3)] [N (12)] [EPS (1e-8), the run's]: does Adam still move every parameter of a net? By tensor from the checkpoint's own averages: the weights' size, the gradient's (root of the second moment, its bias taken out), the share of values whose
gradient is within 10 times of Adam's EPS, and the step an update takes of the weight's size; the N tensors with the smallest gradients and the N with the smallest steps. A share of the first kind over a few % means a part of the net is dying. The last line, MOVES or STANDS: over half of a layer's values at the floor, or a layer whose update is under 1e-5 of its weights (at the LR given)"""
import sys,os,numpy as np
sys.path.insert(0,os.environ.get("MAXTOOLS","/root/ph/tools")); from ckcheck import *
T=tensors(rd(sys.argv[1])); lr=float(sys.argv[2]) if len(sys.argv)>2 else 1e-3; N=int(sys.argv[3]) if len(sys.argv)>3 else 12; E=float(sys.argv[4]) if len(sys.argv)>4 else 1e-8; R=[]
for k in T:
    if k+".v" not in T: continue
    w,m,v=[T[a].astype("f8").ravel() for a in (k,k+".m",k+".v")]; g=np.sqrt(v); s=lr*np.abs(m)/(g+E); R.append((k,T[k].shape,np.sqrt((w*w).mean()),np.sqrt((v).mean()),np.median(g),100*(g<10*E).mean(),np.sqrt((s*s).mean())/max(np.sqrt((w*w).mean()),1e-12)))
h="%-12s %-24s %9s %10s %10s %8s %10s"%("tensor","shape","weight","gradient","median g","floor %","step/size"); p=lambda r:print("%-12s %-24s %9.3g %10.3g %10.3g %8.2f %10.3g"%(r[0],"x".join(map(str,r[1])),*r[2:]))
print(len(R),"tensors; the worst share within 10 times of eps: %.2f %%"%max(r[5] for r in R)); print("smallest gradients\n"+h); [p(r) for r in sorted(R,key=lambda r:r[4])[:N]]
print("smallest steps\n"+h); [p(r) for r in sorted([r for r in R if len(r[1])>1],key=lambda r:r[6])[:N]]; print("sizes:"," ".join("%.4g"%np.sqrt(1+float(T[k].ravel()[0])) for k in sorted((k for k in T if k.startswith("size.")),key=lambda k:int(k[5:]))))
bad=[r[0] for r in R if len(r[1])>1 and (r[5]>50 or r[6]<1e-5)]; print("MOVES: all %d layers"%sum(len(r[1])>1 for r in R) if not bad else "STANDS: %d of %d layers: %s"%(len(bad),sum(len(r[1])>1 for r in R)," ".join(bad)))
