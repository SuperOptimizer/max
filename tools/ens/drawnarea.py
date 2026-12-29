# drawnarea.py LIST: cm2 of drawn ink and blank inside the scored cores of a judge's windows (192 cells of 9.6 um), by label volume, by handarea.py's measure
import sys,os,collections,numpy as np; sys.path.insert(0,"/root/arm/pub"); from handarea import D
from concurrent.futures import ProcessPoolExecutor as E
def one(l):
    t=l.split(); v=t[7]; um=float(t[6]); A=np.array(t[8:20],float).reshape(3,4); d=int(t[3]); h=.5*192*9.6/um; c=np.array(t[:3],float)+d/2; q=A[:,:3]@c+A[:,3]; s=np.linalg.norm(A[:,:3],axis=1).mean(); lum=um/s; lo=np.floor(q-h*s).astype(int); hi=np.ceil(q+h*s).astype(int); B=np.zeros(hi-lo,"u1")
    for k in np.ndindex(*(hi//128-lo//128+1)):
        k=np.array(k)+lo//128; f=v+"/"+".".join(map(str,k))
        if not os.path.exists(f): continue
        a=np.frombuffer(D(open(f,"rb").read()),"u1").reshape(128,128,128); a0=np.maximum(lo,k*128); a1=np.minimum(hi,k*128+128)
        if (a1>a0).all(): B[tuple(slice(*x) for x in zip(a0-lo,a1-lo))]=a[tuple(slice(*x) for x in zip(a0-k*128,a1-k*128))]
    return os.path.basename(v.rstrip("/0")),[float(np.sqrt(sum(float((np.diff(m.astype("i1"),axis=k,prepend=0)==1).sum())**2 for k in range(3))))*(lum*1e-4)**2 for m in (B==255,B==1)]
if __name__=="__main__":
    S=collections.defaultdict(list)
    with E(6) as e:
        for n,a in e.map(one,[l for l in open(sys.argv[1]) if l.strip()]): S[n].append(a)
    for n,a in S.items(): a=np.array(a); print(n,len(a),"windows, ink %.2f cm2 in %d of them, blank %.2f"%(a[:,0].sum(),(a[:,0]>.001).sum(),a[:,1].sum()))
