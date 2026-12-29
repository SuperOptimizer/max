# faceoff.py NAME DIR AIR [K]: how far the face lies from the scan's own edge: K cubes of 256 by lot; the scan along the normal, -8 to 8 voxels round the face, averaged over 5 x 5 rays (10 voxels) of the sheet; the edge: where that profile crosses half the way between its least grey outside (-5 to 0 before it) and its most inside (0 to 5), the crossing nearest to the face; and where it crosses AIR
import sys,os,subprocess,numpy as np; sys.path.insert(0,"/root/dn/max/tools"); os.environ["MAX_BOX"]="/root/dn/max/out/box"
from zr import read; from scipy.ndimage import map_coordinates,uniform_filter; from concurrent.futures import ProcessPoolExecutor
n,D=sys.argv[1:3]; air=float(sys.argv[3]); K=int(sys.argv[4]) if len(sys.argv)>4 else 40; T=np.loadtxt(D+"/tiles.txt",int); T=T[np.random.default_rng(3).permutation(len(T))[:K]]; H,W=[int(v) for v in open(D+"/map.txt").read().split()[:2]]; X=np.memmap(D+"/nodes.f4","<f4","r",shape=(H,W,3)); S=np.arange(-8,8.01,.25)
def one(t):
    f=f"/root/dn/thin/g-{n}-{t[0]}-{t[1]}-{t[2]}"; subprocess.run(["/root/dn/maxnew/out/dense","box",D,D+"/ct",*(str(int(v)*128) for v in t),"256",f+".u8"],env={**os.environ,"FACES":f+".f4"},stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    if not os.path.exists(f+".f4"): return np.zeros((0,4),"f4")
    F=np.fromfile(f+".f4","<f4").reshape(-1,8); [os.remove(f+x) for x in(".u8",".f4") if os.path.exists(f+x)]; F=F[(F[:,4].astype(int)&2)>0]
    if len(F)<1000: return np.zeros((0,4),"f4")
    a=np.array(t)*128-16; A=np.asarray(read(D+"/ct",*(int(v) for v in a),288,288,288),"f4"); q=np.rint(F[:,:2]*4).astype(int); out=[]
    for turn in np.unique(q[:,1]//4000):   # stretches of the strip
        m=q[:,1]//4000==turn; G=F[m]; g=q[m]; r0,c0=g.min(0); h,w=g.max(0)-(r0,c0)+1
        if h*w>4e6: continue
        r,c=G[:,0],G[:,1]; i=np.clip(r.astype(int),0,H-2); j=np.clip(c.astype(int),0,W-2); u=(r-i)[:,None]; v=(c-j)[:,None]; P=(X[i,j]*(1-v)+X[i,j+1]*v)*(1-u)+(X[i+1,j]*(1-v)+X[i+1,j+1]*v)*u; N=G[:,5:8]; P=P+G[:,2:3]*N; ok=np.isfinite(P).all(1); P,N,G,g=P[ok],N[ok],G[ok],g[ok]
        if not len(P): continue
        Q=(P[:,None]+S[None,:,None]*N[:,None]-a).reshape(-1,3).T; p=map_coordinates(A,Q,order=1,mode="nearest").reshape(len(P),-1); Z=np.zeros((h,w,len(S)),"f4"); M=np.zeros((h,w),"f4"); e=g-(r0,c0); Z[e[:,0],e[:,1]]=p; M[e[:,0],e[:,1]]=1; Z=uniform_filter(Z,(5,5,0),mode="constant"); M=uniform_filter(M,5,mode="constant"); p=Z[e[:,0],e[:,1]]/np.maximum(M[e[:,0],e[:,1]],1e-6)[:,None]
        lo=p[:,(S>=-5)&(S<=0)].min(1); hi=p[:,(S>=0)&(S<=5)].max(1); res=[]
        for th in((lo+hi)/2,np.full(len(p),air)):
            x=(p[:,:-1]<th[:,None])&(p[:,1:]>=th[:,None]); s=S[:-1]+.25*(th[:,None]-p[:,:-1])/np.maximum(p[:,1:]-p[:,:-1],1e-6); s=np.where(x,s,99.); k=np.abs(s).argmin(1); res.append(s[np.arange(len(p)),k])
        out.append(np.c_[res[0],res[1],hi-lo,G[:,3],(G[:,4].astype(int)&4)>0])
    return np.concatenate(out).astype("f4") if out else np.zeros((0,5),"f4")
if __name__=="__main__":
    with ProcessPoolExecutor(12) as e: R=np.concatenate([r for r in e.map(one,T) if r.shape[1]==5])
    print(n,len(R),"read face points,",K,"cubes; contrast outside to inside, greys: median %.0f, under 15 on %.3f"%(np.median(R[:,2]),(R[:,2]<15).mean()))
    for nm,m in(("trusted",R[:,4]>0),("all read",R[:,4]>=0),("trusted, evidence over .2",(R[:,4]>0)&(R[:,3]>.2)),("trusted, evidence 0 and less",(R[:,4]>0)&(R[:,3]<=0))):
        d=R[m]; print(f"  {nm} ({len(d)}):"); 
        for l,k in(("half the fall",0),(f"grey {air:.0f}",1)): x=d[:,k]; z=np.abs(x)<50; y=x[z]; print(f"     edge at {l}: none within 8 voxels {1-z.mean():.3f}; its place against the face: median {np.median(y):+.2f}, middle 80 % {np.quantile(y,.1):+.2f} to {np.quantile(y,.9):+.2f}; off by 1 voxel or more {(np.abs(x)>=1).mean():.3f}, by 2 or more {(np.abs(x)>=2).mean():.3f}")
