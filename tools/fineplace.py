"""fineplace.py CELLS.npy LABELSCAN UM_A OTHER LEVEL UM_B KIND TRANSFORM OUT.tsv [N]: for each cell of 128^3 of the labels' scan (rows z y x in cells), where its papyrus lies in another scan or reconstruction: the matrix 3 x 4, z y x, from the labels' scan's
voxels to the other's at level 0, for train's ITEMS field 11. KIND: fwd / inv, the team's registration (tools/tps.py) from the labels' scan to the other or the other way; vct, a vctomo-align transform (its align.py beside it).
The matrix is the transform's at the cell, and the shift that is left, found by matching the fine structure (64^3 voxels at the cell's centre, bands between .7 and 4 voxels, +- 8 voxels): the median of the cell's own and its neighbours' within
2 cells that match (r > .5). A cell without three such, or whose matches lie further than 10 um from that median (half of them), is left out. N: only the first N, for a look."""
import os, sys, numpy as np; H=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,H)
from volget import *; from tps import Reg
S=64; M=8
def blur(v,s):
    for ax in range(3):
        k=np.fft.fftfreq(v.shape[ax]); q=[1,1,1]; q[ax]=-1; v=np.fft.ifft(np.fft.fft(v,axis=ax)*np.exp(-2*(np.pi*k*s)**2).reshape(q),axis=ax).real
    return v
def hp(v,m): v=v.astype(np.float32); v=np.where(m,v,v[m].mean() if m.any() else 0); return blur(v,.7)-blur(v,4)
def match(A,V,f,J,c):
    """the shift (voxels of A, z y x) at which the papyrus of A round c lies in V placed by J [4][3], and its correlation"""
    o=c-S//2; W=S+2*M; g=np.stack(np.meshgrid(*[np.arange(W)]*3,indexing="ij"),-1).reshape(-1,3)+o-M; p=(np.c_[g,np.ones(len(g))]@J+.5)/f-.5
    lo=np.floor(p.min(0)).astype(int); d=np.ceil(p.max(0)).astype(int)+2-lo; x=A.box(o,(S,)*3); z=V.box(lo,d).astype(np.float32); p-=lo; w0=np.floor(p).astype(int); t=p-w0; y=0
    for e in np.ndindex(2,2,2): y=y+z[tuple((w0+e).T)]*np.prod(np.where(e,t,1-t),1)
    z=y.reshape(W,W,W); mx=x>0; mz=z>0
    if mx.mean()<.5 or mz.mean()<.5: return -1,np.zeros(3)
    x=hp(x,mx)*mx; z=hp(z,mz)*mz; x-=x.mean(); n3=2*M+1; ir=lambda q: np.fft.irfftn(q,s=(W,)*3)[:n3,:n3,:n3]; F=np.pad(x,((0,2*M),)*3); G=np.conj(np.fft.rfftn(np.pad(np.ones((S,)*3),((0,2*M),)*3)))
    n=ir(np.fft.rfftn(z)*np.conj(np.fft.rfftn(F))); e2=ir(np.fft.rfftn(z*z)*G); e1=ir(np.fft.rfftn(z)*G)/S**3; r=n/np.sqrt((x*x).sum()*np.maximum(e2-S**3*e1**2,1e-9)); m=np.unravel_index(r.argmax(),r.shape); s=np.array(m,float)
    for ax in range(3):
        if 0<m[ax]<2*M: h=[r[tuple(m[j]+(v if j==ax else 0) for j in range(3))] for v in (-1,0,1)]; s[ax]+=.5*(h[0]-h[2])/(h[0]-2*h[1]+h[2])
    return float(r.max()),s-M
if __name__=="__main__":
    K,a,ua,b,lv,ub,kind,tr,out=sys.argv[1:10]; K=np.load(K)[:,:3].astype(int); K=K[:int(sys.argv[10])] if len(sys.argv)>10 else K; ua=float(ua); lv=int(lv); f=2**lv
    if kind=="vct": sys.path.insert(0,os.path.dirname(os.path.abspath(tr))); import align; T=align.Transform(tr)
    else: R=Reg(tr); T=R.fwd if kind=="fwd" else R.inv
    A=Vol(a,0); V=Vol(b,lv); top=np.array(V.shape)*f; k=np.stack(np.meshgrid(*[np.linspace(-128,128,5)]*3,indexing="ij"),-1).reshape(-1,3); X=np.c_[k,np.ones(len(k))]; C=K*128+64
    Y=T((k[None]+C[:,None]).reshape(-1,3)[:,::-1].astype(float))[:,::-1].reshape(len(C),-1,3); J=np.stack([np.linalg.lstsq(X,y,rcond=None)[0] for y in Y]); bend=np.array([np.abs(X@j-y).max() for j,y in zip(J,Y)])
    J[:,3]-=np.einsum("nk,nkj->nj",C,J[:,:3]); inside=((Y.min(1)>16)&(Y.max(1)<top-16)).all(1); print(f"{len(K)} cells, {inside.sum()} inside; a cell's own bend past its matrix at most {bend.max()*float(ub):.1f} um",flush=True)
    with ThreadPoolExecutor(int(os.environ.get("JOBS","8"))) as ex: Q=list(ex.map(lambda i: match(A,V,f,J[i],C[i]) if inside[i] else (-1,np.zeros(3)),range(len(K))))
    r=np.array([q[0] for q in Q]); s=np.array([q[1] for q in Q]); n=0; e=[]
    with open(out,"w") as h:
        print(f"# {a} -> {b} level 0, z y x; {tr}; cell, matrix",file=h)
        for i in range(len(K)):
            j=(np.abs(K-K[i]).max(1)<=2)&(r>.5)
            if not inside[i] or j.sum()<min(3,len(K)): continue
            m=np.median(s[j],0); d=np.sqrt(((s[j]-m)**2).sum(1))*ua
            if np.median(d)>10 or (r[i]>.5 and d[(np.flatnonzero(j)==i)].max()>10): continue
            B=J[i].T.copy(); B[:,3]+=B[:,:3]@m; print(*K[i],*("%.8g"%v for v in B.ravel()),sep="\t",file=h); n+=1; e.append(np.median(d))
    print(f"r: median {np.median(r[inside]):.2f}; shifts um: median {np.median(np.sqrt((s[r>.5]**2).sum(1)))*ua:.1f}; {n} cells written, matches within {np.median(e):.1f} um of their median (half of them), {GOT[0]/1e9:.2f} GB; FINEPLACE DONE")
