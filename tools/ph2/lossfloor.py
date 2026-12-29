"""lossfloor.py LIST [--p 512] [--heads .2] [--sharp LO,HI]: by kind of label, the loss of a net that answers each cell with just what is asked for (a soft target's loss does not end at 0), and what its dice alone comes to; the crops as score reads them. With lossby.py's constant these are the two ends of the scale"""
import sys,os,collections,numpy as np
from concurrent.futures import ProcessPoolExecutor
sys.path[:0]=["/root/ph2",os.path.dirname(os.path.abspath(__file__))]
from handens import look
from lossby import kind
a=sys.argv[1:]; g=lambda k,d: type(d)(a[a.index(k)+1]) if k in a else d; P,HD=g("--p",512),g("--heads",.2); SH=g("--sharp",""); n=P//4
def ent(t): t=np.clip(t,1e-9,1-1e-9); return -(t*np.log(t)+(1-t)*np.log(1-t))
def pool(x): m=x.shape[0]//2; return x.reshape(m,2,m,2,m,2).mean((1,3,5))
def one(l):
    t=l.split(); d=int(t[3]); um=float(t[6]); s=d-64; e=2.4/um; e=1. if abs(e-1)<2e-3 else e; c=.5*(s-1)+.5+e*(4*np.arange(n)+2-P/2); x=look(t[7],np.stack(np.meshgrid(c,c,c,indexing="ij"),-1)+np.array(t[:3],int)+32,np.array(t[8:20],float).reshape(3,4)).reshape(n,n,n)
    p=np.maximum(x.astype(float)-1,0)/254
    if SH: lo,hi=map(float,SH.split(",")); y=(x>0)&(x!=2); p=np.where(y,(p>=hi)*1.,p); x=np.where(y&(p==0)&((x.astype(float)-1)/254>lo),0,x)
    k=x>0; o=k&(x!=2); T=p[o]; N=max(o.sum(),1); dice=1-(2*(T*T).sum()+1)/(2*T.sum()+1); L=ent(T).sum()/N+dice; A=p*k; B=k*1.; h=0
    for _ in range(2): A,B=pool(A),pool(B)
    for _ in range(4):
        h+=(ent(A/np.maximum(B,1e-6))*B).sum()/max(B.sum(),1e-6); A,B=pool(A),pool(B)
    return kind(l),L+HD*h,dice,T.mean() if len(T) else 0
if __name__=="__main__":
    D=collections.defaultdict(list)
    with ProcessPoolExecutor(8) as Q:
        for k,*v in Q.map(one,[l for l in open(a[0]) if len(l.split())==20]): D[k].append(v)
    for k,v in sorted(D.items()): m=np.mean(v,0); print("%-16s %4d crops: the loss of the very target %.3f (dice alone %.3f); mean target %.3f"%(k,len(v),*m))
