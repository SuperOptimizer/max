"""gauge.py LIST [--p 512] [--heads .2]: the training loss of the teachers' own maps as the answer to the hands' labels, where a scan has both (the stretched mean, /root/lab/big/ens-*): what a good reader of ink gets on this scale, between lossby.py's constant and lossfloor.py's very target. Crops as score reads them, cells both know.
The mean as it stands is no answer to a cross-entropy (0 on a cell that hands call ink), so it is given a slope and an offset in its logit, the best for all crops of a set together; the same is done with a constant; beside them the order of ink above blank inside the crops together.
Then the same maps spoilt by smooth noise (as broad as a stroke) until that order is .9, .85, .8, .75, .7: which loss belongs to which score"""
import sys,os,glob,json,collections,numpy as np
from concurrent.futures import ProcessPoolExecutor
sys.path[:0]=["/root/ph2",os.path.dirname(os.path.abspath(__file__))]
from handens import look,H
from lossfloor import pool
a=sys.argv[1:]; g=lambda k,d: type(d)(a[a.index(k)+1]) if k in a else d; P,HD=g("--p",512),g("--heads",.2); n=P//4
same=lambda a,b: a[:-1]==b[:-1]   # (the same scan, perhaps on another level: x there = f x + (f - 1) / 2)
def one(l):
    t=l.split(); d=int(t[3]); um=float(t[6]); s=d-64; e=2.4/um; e=1. if abs(e-1)<2e-3 else e; c=.5*(s-1)+.5+e*(4*np.arange(n)+2-P/2); q=np.stack(np.meshgrid(c,c,c,indexing="ij"),-1)+np.array(t[:3],int)+32
    h=look(t[7],q,np.array(t[8:20],float).reshape(3,4)).reshape(n,n,n); T=np.zeros((n,)*3,np.uint8)
    for v,w in E[os.path.basename(t[7])[:-5]]:
        if same(w,t[4]): f=2.**(int(t[4][-1])-int(w[-1])); x=look(v,q,np.c_[np.eye(3)*f,np.full(3,(f-1)/2)]).reshape(n,n,n); T=np.where(T==0,x,T)
    o=(h>0)&(h!=2)&(T>0); y=(h.astype(np.float32)-1)/254; p=np.where(T==2,0,(np.maximum(T,1).astype(np.float32)-1)/254)
    return o,y*o,p*o
def lossof(o,y,p):   # (nt_soft_bce_dice and the coarse heads' mean cross-entropy, all cells open)
    ce=-(y*np.log(p)+(1-y)*np.log(1-p))*o; N=o.sum(); L=ce.sum()/N+1-(2*(p*y*o).sum()+1)/((p*o).sum()+(y*o).sum()+1); A,B,C=y*o,o*1.,p*o; h=0
    for _ in range(2): A,B,C=pool(A),pool(B),pool(C)
    for _ in range(4): m=B>0; q=np.clip(C[m]/B[m],1e-4,1-1e-4); z=A[m]/B[m]; h+=(-(z*np.log(q)+(1-z)*np.log(1-q))*B[m]).sum()/B.sum(); A,B,C=pool(A),pool(B),pool(C)
    return L+HD*h
def logit(p): p=np.clip(p,.004,.996); return np.log(p/(1-p))
def noisy(j):
    from scipy.ndimage import gaussian_filter
    (o,y,p),w,s=j; e=gaussian_filter(np.random.default_rng(s).standard_normal(p.shape).astype(np.float32),8); return o,y,1/(1+np.exp(-(logit(p)+w*e/e.std())/(1+w/2)))   # (kept away from 0 and 1; the slope brings it back)
def order(C):
    I=np.concatenate([c[2][c[1]>.5] for c in C]); B=np.concatenate([c[2][c[0]&(c[1]<.5)] for c in C]); hi,hb=np.histogram(I,2048,(0,1))[0]*1.,np.histogram(B,2048,(0,1))[0]*1.; return (hi*(np.cumsum(hb)-hb/2)).sum()/hi.sum()/hb.sum()
def grid(j): (o,y,p),S=j; z=logit(p); return [lossof(o,y,np.clip(1/(1+np.exp(-(k*z+b))),1e-4,1-1e-4)) for k,b in S]
L=[l for l in open(a[0]) if len(l.split())==20]; J=collections.defaultdict(list); E={}
for l in L:
    t=l.split(); s=os.path.basename(t[7])[:-5]
    if s in H and s not in E: E[s]=[(v,x.split()[4]) for x in {x.split()[7]:x for x in L if "/lab/big/ens-" in x and x.split()[7].split("ens-")[1].split(".")[0] in H[s].split()}.values() for v in [x.split()[7]]]
    if s in H and any(same(v[1],t[4]) for v in E[s]): J[s].append(l)
if __name__=="__main__":
    S=[(k,b) for k in (0,.15,.3,.5,.75,1,1.5,2) for b in (-4,-3,-2.5,-2,-1.5,-1,-.5,0,.5,1,1.5,2)]
    S2=[(k,b) for k in (0,.1,.2,.35,.6,1,1.7,3,5) for b in (-3,-2.25,-1.5,-1,-.5,0,.5,1)]
    with ProcessPoolExecutor(6) as Q:
        for s,v in sorted(J.items()):
            v=[v[i] for i in np.random.default_rng(1).permutation(len(v))[:48]]; v=list(dict.fromkeys(v)); C=[c for c in Q.map(one,v) if (c[1]>.5).sum()>=200 and (c[0]&(c[1]<.5)).sum()>=200]
            if len(C)<4: print(s,len(C),"crops: too few"); continue
            R=np.array(list(Q.map(grid,[(c,S) for c in C]))); m=R.mean(0); i=int(m.argmin()); j=min((x for x in range(len(S)) if S[x][0]==0),key=lambda x: m[x]); I=np.concatenate([c[2][c[1]>.5] for c in C]); B=np.concatenate([c[2][c[0]&(c[1]<.5)] for c in C]); hi,hb=np.histogram(I,256,(0,1))[0]*1.,np.histogram(B,256,(0,1))[0]*1.
            print("%-24s %3d crops, ink %.3f of the known: best constant %.3f; the teachers' mean %.3f (slope %g, offset %g); as it stands, .02 to .98: %.3f; ink above blank %.3f"%(s,len(C),len(I)/(len(I)+len(B)),m[j],m[i],*S[i],np.mean([lossof(o,y,np.clip(p,.02,.98)) for o,y,p in C]),(hi*(np.cumsum(hb)-hb/2)).sum()/hi.sum()/hb.sum()),flush=True)
            row=[]
            for w in (2,4,6,9,14,30): D=list(Q.map(noisy,[(c,w,x) for x,c in enumerate(C)])); R2=np.array(list(Q.map(grid,[(c,S2) for c in D]))).mean(0); row.append("%.2f: %.3f"%(order(D),R2.min()))
            print("    spoilt by noise, order: loss at the best slope and offset   "+",  ".join(row),flush=True)
