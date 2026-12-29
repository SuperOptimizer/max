"""hand.py ID: how a strip lies in the scan. Prints the share of its ground on which our pictures of the core side (outer end left, rows downwards) are a true view and no mirror image, and whether z grows or falls down the rows.
Right is -column, down is +row; in x y z their product points away from who looks, so it must point away from the core where the view is true. hand(ID) gives the two shares; the core of a height is the mean of the strip's nodes within 100 cells of it."""
import os,sys,numpy as np
def hand(i,n=600):
    h=int(open(f"new/{i}/s.txt").read().split()[0]); X=np.memmap(f"new/{i}/s.xyz.f4","<f4","r").reshape(h,-1,3); w=X.shape[1]; R=np.random.default_rng(0); q=np.array(X[::max(1,h//96),::64]); V=[]; Z=[]
    for _ in range(40*n):
        r,c=int(R.integers(0,h-24)),int(R.integers(0,w-24)); a,b,d=(np.array(X[r+u,c+v],"f8")[::-1] for u,v in ((0,0),(20,0),(0,20))); k=np.abs(q[...,0]-a[2])<100
        if not np.isfinite(a+b+d).all() or k.sum()<20: continue
        m=np.nanmean(q[k],0); V.append(np.dot(np.cross(a-d,b-a),[m[2]-a[0],m[1]-a[1],0])<0); Z.append(b[2]>a[2])
        if len(V)==n: break
    assert len(V)>=n//4,"too little ground to tell how the strip lies"; return float(np.mean(V)),float(np.mean(Z))
if __name__=="__main__": print("%s: a true view on %.2f of the ground, z grows downwards on %.2f"%(sys.argv[1],*hand(sys.argv[1])))
