"""lossby.py LIST TRAIN.tsv [--steps N 400] [--hidew .25] [--heads .2] [--place 1] [--sets]: the training loss by kind of label, N steps at a time, beside the loss of the best constant answer on the same crops (one value for the answer and one for the coarse heads, the best for each kind):
a net that says nothing about the place cannot do better than that. Windows of Paris 4's map alone have no such figure here. first24.c's loss: cross-entropy and dice on the open labelled cells, cross-entropy on those blank by place, a quarter of it on hidden ones, .2 on each of four coarse heads. --sets: each set of hand labels by itself, and how far the loss lies under that constant's on the same crops (- better), with its error"""
import sys,os,collections,numpy as np
def kind(l):
    t=l.split(); n=os.path.basename(t[7]) if len(t)==20 else ""
    return ("map" if len(t)<20 else "paris 4 hand" if "p4-gp25" in n else "paris 3" if "HercParis3" in n else "boxes" if __import__("re").search(r"-z\d+-y\d+-x\d+",n) else "own mean" if n.startswith("ens-") else "atlas" if n.startswith("atlas") else "hand")+(" 2.4" if float(t[6])<3 else " 8-9")
def const(R,hidew,heads,place):   # R: rows of N T Npl Nh Th -> the best constants' loss
    N,T,B,H,U=R.T; v=(np.arange(1,400)/400)[:,None]; a=-np.log(v); b=-np.log(1-v); f=lambda n,t: np.where(n>=1,(t*a+(n-t)*b)/np.maximum(n,1),0)
    x=f(N,T)+np.where(N>=1,1-(2*v*T+1)/(v*N+T+1),0)+place*np.where(B>=1,b,0)+hidew*f(H,U); A=N+B+H; q=(T+U)/np.maximum(A,1); h=q*a+(1-q)*b; i,j=x.mean(1).argmin(),h.mean(1).argmin()
    return x[i].mean()+4*heads*h[j].mean(),v[i,0],x[i]+4*heads*h[j]
if __name__=="__main__":
    a=sys.argv[1:]; g=lambda k,d: type(d)(a[a.index(k)+1]) if k in a else d; n,hw,hd,pl=g("--steps",400),g("--hidew",.25),g("--heads",.2),g("--place",1.); L=open(a[0]).readlines(); K=[kind(l) for l in L]; S="--sets" in a; K=[os.path.basename(l.split()[7])[:-5].replace("all-","").replace("pherc","")+k[k.rindex(" "):] if S and "hand" in k else "" if S else k for l,k in zip(L,K)]; D=collections.defaultdict(list)
    for l in open(a[1]):
        t=l.split("\t")
        if len(t)>=16 and K[int(t[5])]: D[K[int(t[5])]].append([float(t[0]),float(t[1]),*map(float,t[11:16])])
    s0=min(v[0][0] for v in D.values()); s1=max(v[-1][0] for v in D.values()); E=np.arange(s0,s1+1,n); print("%-16s crops  best constant (its answer)   loss, %d steps at a time from %d"%("",n,s0))
    for k,v in sorted(D.items()):
        v=np.array(v); c=const(v[:,2:],hw,hd,pl) if "map" not in k else (np.nan,)*3; d=v[:,1]-c[2]; print("%-16s %5d  %.3f (%.2f)   "%(k,len(v),*c[:2]),("%+.3f+-%.3f   "%(d.mean(),d.std()/len(d)**.5) if S else ""),*[" ".join("%.3f"%v[(v[:,0]>=e)&(v[:,0]<e+n),1].mean() if ((v[:,0]>=e)&(v[:,0]<e+n)).any() else "  -  " for e in E)])
