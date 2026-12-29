"""handens.py LIST: at the windows of the hand labels whose scan also has a volume of the teachers' mean (/root/lab/big/ens-*): what target the mean gives where hands marked ink and where they marked blank papyrus (cells of 9.6 um, labels as the trainer reads them)"""
import sys,os,glob,json,numpy as np
from concurrent.futures import ProcessPoolExecutor
sys.path[:0]=["/root/maxd/tools","/root/maxd/tools/ph1"]
from zr import read
H={"all-pherc0139-v4":"P139r","all-pherc1667-v3":"P1667","pherc0172-nader-chen":"P172 P172b","all-pherc0009b-v2":"P9b"}
def look(v,g,A):
    q=np.floor(g@A[:,:3].T+A[:,3]+.5).astype(int).reshape(-1,3); lo=q.min(0); hi=q.max(0)+1; sh=json.load(open(v+"/.zarray"))["shape"]; a=np.maximum(lo,0); b=np.minimum(hi,sh); L=np.zeros(hi-lo,np.uint8)
    if (b>a).all(): L[tuple(slice(i,j) for i,j in zip(a-lo,b-lo))]=read(v,*a,*(b-a))
    return L[tuple((q-lo).T)]
def one(j):
    l,E=j; t=l.split(); d=int(t[3]); um=float(t[6]); s=d-64; e=2.4/um; e=1. if abs(e-1)<2e-3 else e; c=.5*(s-1)+.5+e*(4*np.arange(16,240)+2-512); at=np.array(t[:3],int)+32
    g=np.stack(np.meshgrid(c,c,c,indexing="ij"),-1)+at; h=look(t[7],g,np.array(t[8:20],float).reshape(3,4)); k=((h>127)|(h==1)|((h>2)&(h<14))); 
    if not k.any(): return None
    g=g.reshape(-1,3)[k]; h=h[k]>127; T=np.zeros(len(g),int)
    for v,A in E: x=look(v,g,A); T=np.where(T==0,x,T)
    return h,T
if __name__=="__main__":
    R=np.random.default_rng(1); L=[l for f in sorted(glob.glob(sys.argv[1])) for l in open(f)]; M={}
    for l in L:
        t=l.split()
        if len(t)>=20 and "/lab/big/ens-" in t[7]: M.setdefault((t[7],t[4]),np.array(t[8:20],float).reshape(3,4))
    J={}
    for l in L:
        t=l.split()
        if len(t)<20: continue
        n=os.path.basename(t[7])[:-5]
        if n in H:
            E=[(v,A) for (v,c),A in M.items() if c==t[4] and v.split("ens-")[1].split(".")[0] in H[n].split()]
            if E: J.setdefault((n,os.path.basename(os.path.dirname(t[4]))[:22]),[]).append((l,E))
    with ProcessPoolExecutor(4) as P:
        for k,v in J.items():
            v=[v[i] for i in R.permutation(len(v))[:48]]; r=[x for x in P.map(one,v) if x is not None]
            h=np.concatenate([x[0] for x in r]); T=np.concatenate([x[1] for x in r]); kn=T>0; p=(np.maximum(T,1)-1)/254.; p[T==2]=0
            b=np.bincount((p[kn&~h]*254+.5).astype(int),minlength=255).astype(float); i=np.bincount((p[kn&h]*254+.5).astype(int),minlength=255).astype(float); auc=(i*(np.cumsum(b)-b/2)).sum()/max(i.sum()*b.sum(),1)
            q=lambda m: "known %4.1f %%; target 0 %4.1f, to .1 %4.1f, to .25 %4.1f, to .5 %4.1f, over .5 %4.1f %%, mean %.3f"%(100*kn[m].mean(),*[100*(x[kn[m]]).mean() for x in (p[m]<.005,p[m]<.1,p[m]<.25,p[m]<.5,p[m]>=.5)],p[m][kn[m]].mean())
            print(k[0],k[1],len(r),"windows; ink cells",h.sum(),"blank",(~h).sum(),"; score of the target against the hands %.3f"%auc); print("   hands' ink  ",q(h)); print("   hands' blank",q(~h),flush=True)
