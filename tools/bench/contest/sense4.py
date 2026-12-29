"""sense4.py K JA JB: two solves of one slab with either sense: unmet weight by height (22 blocks), by angle and by distance from the centre line, paired"""
import sys, numpy as np
K,A,B=sys.argv[1:4]; U=np.loadtxt("umb0.txt"); sl={l.split()[0]:list(map(int,l.split()[1:])) for l in open("slabs.txt")}; z0=sl[K][0]; R=[]
for D in (A,B):
    f=open(f"{D}/{K}.g","rb"); n,m=map(int,f.readline().split()[1:]); np.fromfile(f,"i4",n); E=np.fromfile(f,[("a","i4"),("b","i4"),("k","i4"),("w","f4")],m); c=np.fromfile(f"{D}/{K}.n","i4")[:n]; un=(c[E["b"]]-c[E["a"]]!=E["k"])*E["w"].astype("f8"); R.append((un,E["w"].astype("f8"),E["a"],c))
C=np.load(f"{A}/{K}.geo.npz")["c"].astype("f8"); print("centres", C.min(0),C.max(0)); 
if __name__=="__main__":
    C=C*(2 if C[:,1:].max()<4500 else 1); C[:,0]+= 0 if C[:,0].min()>1000 else z0; a=R[0][2]; g=a<len(C); g&=abs(C[np.minimum(a,len(C)-1)]).sum(1)>0; p=C[a[g]]; dy=p[:,1]-np.interp(p[:,0],U[:,0],U[:,1]); dx=p[:,2]-np.interp(p[:,0],U[:,0],U[:,2]); an=((np.arctan2(dy,dx)/2/np.pi%1)*24).astype(int); r=np.minimum(np.hypot(dy,dx)//300,11).astype(int); h=np.clip((p[:,0]-p[:,0].min())//32,0,21).astype(int)
    for nm,q,N in (("height",h,22),("angle x15",an,24),("distance x300 voxels",r,12)):
        x,y,w=[np.bincount(q,v[g],N) for v in (R[0][0],R[1][0],R[0][1])]; d=y-x; print(nm,f"{B} less {A}: {d.sum():.0f}, mean {d.mean():.0f} +- {d.std()/N**.5:.0f}, higher in {(d>0).mean():.2f}"); print("   share", (x/np.maximum(w,1)).round(3).tolist()); print("   diff", d.round().astype(int).tolist())
    d=R[1][3]-R[0][3]; v,k=np.unique(d-np.median(d).astype(int),return_counts=True); o=np.argsort(-k)[:8]; print("numbers differ by",dict(zip(v[o].tolist(),(k[o]/len(d)).round(3).tolist())))
