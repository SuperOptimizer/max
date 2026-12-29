"""cutout.py MAP LABDIR R DARK.npz C0-C1 ..: holdfine.py for whole columns of the strip and the dark patches at once: out of the volumes LABDIR/*.zarr go the cubes of 4 voxels that the sheet passes within R voxels along its normal, for the columns C0-C1 (all rows) and wherever DARK says so. The turns over and under keep theirs. CUT.npz: what was marked, for the check"""
import sys,os,glob,json,numpy as np; sys.path[:0]=[os.path.dirname(os.path.abspath(__file__))]+os.environ.get("STRIP","").split(":")   # (STRIP: where turnhold.py lies, if not beside this file)
A=sys.argv[1:]; sys.argv=[sys.argv[0],A[0],A[1],A[2]]; import holdfine as H; from turnhold import ground; from concurrent.futures import ProcessPoolExecutor
def part(j):
    a,b,x,g=j; H.S=[(0,x.shape[1]-2)]; return H.marks(x,g) if g.any() else np.zeros(0,np.int64)
if __name__=="__main__":
    X,g=ground(A[0]); z=np.load(A[3]); w=int(z["w"]); c0=int(z["c0"]); D=np.zeros(g.shape,bool); D[:,c0:c0+w]=np.unpackbits(z["dark"],axis=1)[:,:w]>0
    for s in A[4:]: a,b=map(int,s.split("-")); D[:,a:b+1]=True
    print("nodes taken out",D.sum(),"of which the strip has",(D&(g>=1)).sum()); cs=np.flatnonzero(D.any(0)); J=[(a,a+260,np.asarray(X[:,a:a+260]),np.where(D[:,a:a+260],g[:,a:a+260],0)) for a in range(cs.min(),cs.max()+1,256)]
    with ProcessPoolExecutor(8) as e: K=np.unique(np.concatenate(list(e.map(part,J))))
    c=np.stack([K>>40,(K>>20)&0xfffff,K&0xfffff],1); ch=c//32; key=ch@np.array([1<<40,1<<20,1]); o=np.argsort(key,kind="stable"); st=np.r_[np.unique(key[o],return_index=True)[1],len(o)]; E={tuple(ch[o[a]]):c[o[a:b]]%32 for a,b in zip(st[:-1],st[1:])}; print(len(K),"cubes of 4 in",len(E),"chunks",flush=True); tot=np.zeros(2)
    for V in sorted(glob.glob(A[1]+"/*-x[0-9]*[0-9].zarr")):
        s=json.load(open(V+"/.zarray")).get("dimension_separator","."); J=[(V+"/"+s.join(map(str,k)),v) for k,v in E.items()]; J=[j for j in J if os.path.exists(j[0])]
        if not J: continue
        with ProcessPoolExecutor(12) as e: q=np.array(list(e.map(H.one,J,chunksize=8))).reshape(-1,2).sum(0)
        tot+=q
    print("CUTOUT of the face voxels in those chunks %.3f taken out (%d)"%(tot[1]/max(tot[0],1),tot[1]))
