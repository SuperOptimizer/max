"""wall7.py count BOXES.tsv OUT NAME WALLS  the net's answers by kind of ground, 256 levels, by blocks of 64^3, into OUT/h-NAME.npz (wall7.sh has read the boxes into OUT/m/BOXNAME, grab7.py the labels)
wall7.py show OUT NAME                 the table, NAME against all nets counted before it
Kinds: ink (the readers' mean over .518); face without ink (the painted 40 um where it is .30 and under); behind it (papyrus with code 1); wall: the even wall at the edge of the scan's mask, from WALLS/wall-BOXNAME.npz (o: corner, s: shape, m: packed bits; the label volumes leave it unknown); air (code 2)"""
import sys,os,glob,numpy as np
from falseink import box,at
K=["ink","face without ink","behind it","wall","air"]; C=64
def count(tsv,O,nm,WALLS):
    H=[]; N=[]
    for l in open(tsv):
        if not l.strip() or l[0]=="#": continue
        n,z,y,x,d,ct,la,um=l.split(); d=int(d); o=np.array([int(z),int(y),int(x)]); lo=-(-o//192)*192; w=(o+d)//192*192-lo; assert (w>0).all(),n
        L,_=box(f"{O}/dense/{n}.zarr",lo,w,".",128); v,miss=box(f"{O}/m/{n}",lo,w,"/",192); assert not miss,(n,"blocks missing",miss); X=np.zeros(L.shape,bool); f=f"{WALLS}/wall-{n}.npz"
        if os.path.exists(f): q=np.load(f); m=np.unpackbits(q["m"])[:np.prod(q["s"])].reshape(q["s"])>0; a=np.maximum(q["o"],lo); b=np.minimum(q["o"]+q["s"],lo+w); X[tuple(slice(i,j) for i,j in zip(a-lo,b-lo))]=m[tuple(slice(i,j) for i,j in zip(a-q["o"],b-q["o"]))]
        p=(L.astype("f4")-1)/254; k=np.full(L.shape,5,"u1"); k[(L>2)&(p<=.30)]=1; k[L==1]=2; k[L==2]=4; k[(L>2)&(p>.518)]=0; k[X]=3
        a,b,c=np.ogrid[:w[0],:w[1],:w[2]]; bk=(a//C*(w[1]//C)+b//C)*(w[2]//C)+c//C; nb=int(bk.max())+1; g=(k<5)&(v>0); H.append(np.bincount(((bk[g]*5+k[g])*256+v[g]).ravel(),minlength=nb*1280).reshape(nb,5,256).astype("i4")); N.append(n)
    np.savez_compressed(f"{O}/h-{nm}.npz",names=N,**{f"b{i}":h for i,h in enumerate(H)}); os.utime(f"{O}/h-{nm}.npz")
def show(O,nm):
    F=sorted(glob.glob(f"{O}/h-*.npz"),key=os.path.getmtime); A={os.path.basename(f)[2:-4]:np.load(f) for f in F}; B=A[nm]["names"].tolist(); rg=np.random.default_rng(1); v=np.arange(256)/255; W={}
    for i,b in enumerate(B): n=len(A[nm][f"b{i}"]); W[i]=np.concatenate([np.ones((1,n)),np.array([np.bincount(rg.integers(0,n,n),minlength=n) for _ in range(300)])])
    R={}
    for a,z in A.items():
        S={i:np.tensordot(W[i],z[f"b{i}"],1) for i in W}; T=[at(s[0],.5) for s in S[0]]
        for i in W:
            for k in range(5): s=S[i][:,k]; t=np.maximum(s.sum(1),1); R[a,i,k]=(s@v/t,np.array([s[j,x:].sum() for j,x in enumerate(T)])/t,int(s[0].sum()))
    ref=next(iter(A))
    for i,b in enumerate(B):
        for k,q in enumerate(K):
            m,o,c=R[nm,i,k]
            if c<2000: continue
            d=lambda j: "" if ref==nm else f" ({100*(R[nm,i,k][j]-R[ref,i,k][j])[0]:+.2f} +- {100*(R[nm,i,k][j]-R[ref,i,k][j])[1:].std():.2f} against {ref})"
            print(f"WALL7 {nm} {b}, {q}: mean answer {100*m[0]:.1f}{d(0)}, over the threshold of half the ink {100*o[0]:.2f} % +- {100*o[1:].std():.2f}{d(1)}, {c} cells")
{"count":count,"show":show}[sys.argv[1]](*sys.argv[2:])
