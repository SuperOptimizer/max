"""gaps.py N UM OUT.png: narrow gaps in a strip's followed ground, passed over for ink. A pixel is read only where all four nodes round it are of grade 2 or 3, so one marked node costs four squares. In N (s.txt, s.xyz.f4, s.g.u8 and the map's other layers, as unmap.py writes them) nodes of a lower grade get grade 2 where
- they lie in a gap of one or two nodes along a row or a column, with good nodes on both sides;
- the surface runs straight through: each within 1 voxel of its place on the straight line between the two good ones, and these no more than 1.35 times the usual step apart;
- nothing speaks against them but the check's marks for a long, short, narrow or slanting step (s.imp 2, 3, 4, 18) or no mark at all. A cut through another turn, a fold, a crease, a turn out of order, a step of the turn's number (s.rim), air, a mineral grain, the scan's own wall and ground off the papyrus stay shut, whatever the width.
s.g.u8 is changed in place; OUT.png: the strip's rows and columns as in its map, white: filled, one bit a node, so that anyone can take them out again. 41 cm2 of PHerc0332 were the test (docs of 29 December 2026)."""
import sys,os,numpy as np
OK=(0,2,3,4,18)
def fill(X,g,imp,rim,air,grit,wall=None,tol=1.,wide=2,step=8.):   # X in voxels [rows, columns, 3]
    good=(g>=2)&(grit==0); may=(g<2)&np.isfinite(X).all(2)&np.isin(imp,OK)&(rim==0)&(air==0)&(grit==0); b=np.zeros_like(good)
    if wall is not None: may&=~wall; good&=~wall
    for ax in (0,1):
        A,G,M,B=(np.moveaxis(v,ax,0) for v in (X,good,may,b))
        for n in range(1,wide+1):
            L,R=A[:-n-1],A[n+1:]
            with np.errstate(invalid="ignore"):
                e=G[:-n-1]&G[n+1:]&(np.linalg.norm(R-L,axis=2)<step*(n+1)*1.35)
                for k in range(1,n+1): e&=M[k:k+len(L)]&(np.linalg.norm(A[k:k+len(L)]-(L+(R-L)*k/(n+1)),axis=2)<tol)
            for k in range(1,n+1): B[k:k+len(L)]|=e
    return b
squares=lambda m:int((m[1:,1:]&m[1:,:-1]&m[:-1,1:]&m[:-1,:-1]).sum())
def main(N,um,out):
    from PIL import Image; Image.MAX_IMAGE_PIXELS=None; h,w=map(int,open(N+"/s.txt").read().split()[:2]); L=lambda e,m="r":np.memmap(f"{N}/s.{e}.u8","u1",m,shape=(h,w)) if os.path.exists(f"{N}/s.{e}.u8") else None
    X=np.memmap(N+"/s.xyz.f4","f4","r",shape=(h,w,3)); G=L("g","r+"); imp,rim,air,grit=(L(e) for e in ("imp","rim","air","grit")); F=np.zeros((h,w),bool); a0=a1=0
    if imp is None or rim is None: print("GAPS none: this map has no layers imp and rim, nothing is filled"); return
    wall=np.load(N+"/wall.npz",allow_pickle=False)["wall"]>0 if os.path.exists(N+"/wall.npz") else None; z=lambda v,s:np.zeros((h,s.stop-s.start),"u1") if v is None else np.array(v[:,s])
    for c in range(0,w,4096):   # blocks of columns, three nodes of the neighbours with each; the grades are changed only when all are done
        s=slice(max(0,c-3),min(w,c+4099)); f=fill(np.array(X[:,s])*2.-.5,np.array(G[:,s]),z(imp,s),z(rim,s),z(air,s),z(grit,s),None if wall is None else wall[:,s]); F[:,c:c+4096]=f[:,c-s.start:c-s.start+4096]
    t=np.zeros((h,w),bool) if grit is None else np.asarray(grit)>0; a0=squares((np.asarray(G)>=2)&~t); G[F]=2; G.flush(); a1=squares((np.asarray(G)>=2)&~t); q=(8*um*1e-4)**2
    Image.fromarray(F).save(out,optimize=True); print(f"GAPS {F.sum()*q:.1f} cm2 of nodes filled; ground to read {a0*q:.0f} -> {a1*q:.0f} cm2 (+{100*(a1/max(a0,1)-1):.1f} %); {os.path.getsize(out)} bytes")
if __name__=="__main__": main(sys.argv[1],float(sys.argv[2]),sys.argv[3])
