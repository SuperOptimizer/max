# colpic.py OUT.npz NAME=MAP ..: a net's answers on the held-out columns 4 and 8 of PHerc0211's strip, 2 points a node (37 um), core side: the highest of the means over 1.5 voxels from 0 to 5 voxels towards the core. Keys NAME_4, NAME_8: 0 no papyrus, else 1 + 254 p. Dark patches are not cut here
import sys,numpy as np; from scipy import ndimage as nd; from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,"/root/r0211"); from turnjudge_sample import sample; from turnhold import ground
COL={4:(52206,53020,300,1430),8:(55944,56772,280,1470)}; M=8
def one(j):
    x,g,D=j; F=np.isfinite(x[...,0]); Y=np.where(F[...,None],x,0); W=nd.gaussian_filter(F.astype("f4"),1.5); S=np.stack([nd.gaussian_filter(Y[...,i],1.5) for i in range(3)],-1)/np.maximum(W,1e-3)[...,None]
    n=np.cross(np.gradient(S,axis=1),np.gradient(S,axis=0)); n/=np.maximum(np.linalg.norm(n,axis=-1,keepdims=True),1e-6); up=lambda a: np.stack([nd.zoom(a[...,i],(2,2),order=1,grid_mode=True,mode="nearest") for i in range(3)],-1)
    G=np.kron(g&F,np.ones((2,2),bool)); P=up(np.where(F[...,None],x,S))[G].astype("f8"); N=up(n)[G].astype("f8"); A=np.stack([sample(D,P+o*N)[0] for o in np.arange(-1,12)*.5]).astype("f4"); A=nd.uniform_filter1d(A,3,axis=0)[1:-1].max(0); O=np.zeros(G.shape,"u1"); O[G]=np.maximum(np.rint(A),1); return O[:,2*M:-2*M]
if __name__=="__main__":
    X,g=ground("/root/r0211/unroll.map"); J=[];K=[]
    for a in sys.argv[2:]:
        n,d=a.split("=")
        for c,(a0,a1,r0,r1) in COL.items():
            for q in range(a0,a1+1,120): e=min(q+120,a1+1); J.append((X[r0:r1+1,q-M:e+M].astype("f4"),g[r0:r1+1,q-M:e+M]>=1,d)); K.append((n,c))
    with ProcessPoolExecutor(6) as e: Q=list(e.map(one,J))
    np.savez_compressed(sys.argv[1],**{f"{n}_{c}":np.concatenate([q for q,k in zip(Q,K) if k==(n,c)],1) for n,c in dict.fromkeys(K)}); print("PICDONE",sys.argv[2:])
