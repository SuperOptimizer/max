"""sheet306.py pts OUT.npz: (laptop) PHerc0306B's one piece that Reader V3, V4 and Studio have all read (maps3/P306/s000, reverse order): its points, normals and the three maps, one in 6 x 6 pixels
sheet306.py score PTS.npz FIRST=DIR NAME=DIR..: (machine) nets on a scroll no run trains on, against the teachers: DIR/SCAN/K.0.0.u8 are infer --raw's windows of the unseen pair's list (whyr.py at); each net is read at the points, the mean of the layers -2, 0 and 2 voxels along the normal.
The target is made as a label volume is: the teachers' mean stretched between their cutoffs, ink over .5, blank to .05. Errors by blocks of 4.4 mm, paired with FIRST. Agreement with the teachers, not ink"""
import os; import sys,numpy as np
if sys.argv[1]=="pts":
    import tifffile; L=os.path.expanduser("~/labels/out/"); d=L+"sheets/P306/s000/"; m=np.stack([tifffile.imread(d+c+".tif").astype(np.float32) for c in "zyx"],-1); ok=(m>0).all(-1); q=np.load(L+"maps3/P306/s000.npz"); H,W=q["v3"].shape; h,w=ok.shape
    S=6; y=np.arange(3,H-3,S); x=np.arange(3,W-3,S); a=(y+.5)*h/H; b=(x+.5)*w/W; i=np.clip(a.astype(int),0,h-2); j=np.clip(b.astype(int),0,w-2); u=(a-i)[:,None,None]; v=(b-j)[None,:,None]; I,J=np.meshgrid(i,j,indexing="ij"); g=ok[I,J]&ok[I+1,J]&ok[I,J+1]&ok[I+1,J+1]
    P=(m[I,J]*(1-u)+m[I+1,J]*u)*(1-v)+(m[I,J+1]*(1-u)+m[I+1,J+1]*u)*v; du=(m[I+1,J]-m[I,J])*(1-v)+(m[I+1,J+1]-m[I,J+1])*v; dv=(m[I,J+1]-m[I,J])*(1-u)+(m[I+1,J+1]-m[I+1,J])*u; n=np.cross(du,dv); n/=np.maximum(np.linalg.norm(n,axis=-1,keepdims=True),1e-6)
    T=[]
    for k in ("v3r","v4r","str"):
        V=q[k].astype(np.float32); s=np.mean([V[np.ix_(y+e,x+f)] for e in (0,1) for f in (0,1)],0); z=np.min([V[np.ix_(y+e,x+f)] for e in (0,1) for f in (0,1)],0); T.append(np.where(z>0,s,0)); 
    T=np.stack(T,-1); g&=(T>0).all(-1); np.savez_compressed(sys.argv[2],P=P[g].astype(np.float32),n=n[g].astype(np.float32),T=T[g].astype(np.float32)); print(g.sum(),"points")
else:
    from os.path import dirname,abspath; sys.path.insert(0,dirname(abspath(__file__))+"/../ph1"); from unseen import place; NET=[x.split("=") for x in sys.argv[3:]]
    z=np.load(sys.argv[2]); P,N,T=z["P"].astype(float),z["n"].astype(float),z["T"]; p=(T-1)/254; C=np.array([[.28,.64],[.28,.64],[.21,.85]]); O=(-2,0,2); L=[l for l in open("/root/ph2/run/val.lst") if "0306b" in l]; S="20261202112005-8.640um-1.2m-116keV-vctomo-pag1000-masked.zarr"
    def tg(k): lo,hi=C[k].mean(0); t=(p[:,k].mean(1)-lo)/(hi-lo); return t
    val=np.zeros((len(NET),len(P)),np.float32); cnt=np.zeros(len(P)); blk=np.zeros((len(P),3),int)
    for k,l in enumerate(L):
        ct,lab,at,_,c,A=place(l,0); B=np.linalg.inv(A[:,:3]); st=c[1]-c[0]; q=((P-A[:,3])@B.T-at-c[0])/st; m=np.nonzero(((q>36)&(q<219)).all(1))[0]
        if not len(m): continue
        n=N[m]@B.T; n/=np.linalg.norm(n,axis=1,keepdims=True); W=[np.fromfile(f"{d}/{S}/{k}.0.0.u8",np.uint8).reshape((256,)*3) for _,d in NET]
        for o in O:
            r=tuple(np.rint(q[m]+n*o/st).astype(int).T)
            for i,w in enumerate(W): val[i,m]+=w[r]
        cnt[m]+=len(O); blk[m]=at//512
    h=cnt>0; X=np.floor(val[:,h]/cnt[h]).astype(int); t=tg([0,1,2])[h]; i,b=t>.5,t<=.05; blk=np.unique(blk[h],axis=0,return_inverse=True)[1].ravel(); G=blk.max()+1; rg=np.random.default_rng(1)
    def au(w): f=lambda z,c: np.bincount(z[c],w[c],256); return [(lambda A,B: (A*(np.cumsum(B)-B/2)).sum()/max(A.sum()*B.sum(),1))(f(z,i),f(z,b)) for z in X]
    v=au(np.ones(len(blk))); E=np.array([au(np.bincount(rg.integers(0,G,G),minlength=G)[blk].astype(float)) for _ in range(400)]); print("0306B against the teachers, %d points, %d blocks: "%(h.sum(),G)+", ".join("%s %.3f+-%.3f"%(NET[k][0],v[k],E[:,k].std())+(" (%+.3f+-%.3f)"%(v[k]-v[0],(E[:,k]-E[:,0]).std()) if k else "") for k in range(len(NET))))
