"""seamstep.py BEFORE OUT: does the move of a strip (tools/onface.py) jump from one column to the next where two stretches were put together? BEFORE, OUT: paths up to the layer's name (in/N/s, out/N/s).
The jump of the move along the surface's normal, less what it does one column to either side, averaged over 64 rows on ground known before and after: a step keeps its sign from row to row, noise does not. Every column within 60 of a seam is asked, and places without a seam to know what is usual. FAIL: a jump over 2 voxels and over 1.5 times the largest found where there is no seam (steps of 1.5 to 2 voxels put in over a sixteenth of the height stood out on Paris 4). Writes OUT.seamstep.json."""
import sys,os,json,numpy as np
A,B=sys.argv[1:3]; h,w=map(int,open(B+".txt").read().split()[:2]); assert [h,w]==list(map(int,open(A+".txt").read().split()[:2]))
X,Y=(np.memmap(p+".xyz.f4","f4","r",shape=(h,w,3)) for p in (A,B)); g0,g1=(np.memmap(p+".g.u8","u1","r",shape=(h,w)) for p in (A,B)); ST=int(os.environ.get("STRETCH","14336")); R=64; H=60
def jumps(c0,plant=None):   # rows/64 x 2H+1 columns
    s=np.s_[:,c0-H-2:c0+H+2]; x=2*np.asarray(X[s]).astype("f8"); y=2*np.asarray(Y[s]).astype("f8"); k=(np.asarray(g0[s])>1)&(np.asarray(g1[s])>1)&np.isfinite(x[...,0])&np.isfinite(y[...,0])
    d=np.zeros(x.shape); d[1:-1]=np.cross(x[2:]-x[:-2],np.gradient(x,axis=1)[1:-1]); n=d/np.maximum(np.linalg.norm(d,axis=-1,keepdims=True),1e-9); k&=np.isfinite(n[...,0])&(np.linalg.norm(d,axis=-1)>0); m=((y-x)*n).sum(-1) if plant is None else None
    if plant is not None: st,a,b=plant; m=((y-x)*n).sum(-1); m[a:b,H+2:]+=st
    e=np.diff(np.where(k,m,0),axis=1); q=k[:,1:]&k[:,:-1]; j=e[:,1:-1]-(e[:,:-2]+e[:,2:])/2; q=q[:,1:-1]&q[:,:-2]&q[:,2:]; j=np.where(q,np.clip(j,-8,8),0); r=np.arange(0,h-R//2,R//2); J=np.add.reduceat(j,np.arange(0,h,R//2)); N=np.add.reduceat(q.astype(int),np.arange(0,h,R//2)); J=J[:-1]+J[1:]; N=N[:-1]+N[1:]; return np.where(N>=32,J/np.maximum(N,1),np.nan)
top=lambda v: float(np.nanmax(np.abs(v))) if np.isfinite(v).any() else 0.
S=[c for c in range(ST,w-100,ST)]
if not S: print("PASS",B,"no seam: one stretch only"); json.dump(dict(passed=True,limit=2.,usual=[],seams=[]),open(B+".seamstep.json","w")); sys.exit()
rng=np.random.default_rng(1); P=[c for c in rng.integers(H+10,w-H-10,60) if min(c%ST,ST-c%ST)>300]
base=[jumps(c) for c in P]; un=np.array([top(v) for v in base]); allw=np.abs(np.concatenate([np.zeros(1),*(v[np.isfinite(v)] for v in base)]))
print(B,h,w,"places without a seam",len(P),"windows",allw.size,"jump 50/99/99.99 %",np.round(np.quantile(allw,[.5,.99,.9999]),2),"the largest of a place: middle, 90 %, most",np.round(np.quantile(un,[.5,.9,1]),2))
at=[]
for c in S:
    v=jumps(c); i=np.unravel_index(np.nanargmax(np.abs(v)),v.shape) if np.isfinite(v).any() else (0,H); at.append([c,round(top(v),2),int(c-H+i[1]),int(i[0]*R//2),round(top(v[:,H-1:H+1]),2),int(np.isfinite(v[:,H]).sum())])
print("seam: largest jump within 60 columns, its column and row, the largest at the seam itself, windows there"); [print("  ",*a) for a in at]
usual=float(un.max()); limit=max(2.,1.5*usual); bad=[a for a in at if a[1]>limit]; thin=[a[0] for a in at if a[5]<8]
print("FAIL" if bad else "PASS",B,"largest jump near a seam",max([a[1] for a in at],default=0.),"limit",round(limit,2),"steps:",bad,"| seams with fewer than 8 windows of known ground, hardly tested:",thin)
json.dump(dict(passed=not bad,limit=limit,usual=[round(float(q),2) for q in np.quantile(un,[.5,.9,1])],seams=at),open(B+".seamstep.json","w"))
