"""topdist.py PTS.npz UM OUT.npz SCAN:SCALE,.. LIST ..: how far every point of a judge lies from the nearest crop that was ever taught (LISTS; crops on SCAN, whose voxels times SCALE are the judge's): straight distance, and height above the nearest taught ground below it (within 10 mm sideways). The points come back twice, their "turn" the class of the distance, with the classes' names, for topscore.py pair (which prints a line for each)"""
import sys,numpy as np
from scipy import ndimage as nd
Z=dict(np.load(sys.argv[1])); um=float(sys.argv[2]); out=sys.argv[3]; SC=[(a.split(":")[0],float(a.split(":")[1])) for a in sys.argv[4].split(",")]; P=Z["P"]; q=16; C=set()
for f in sys.argv[5:]:
    for l in open(f):
        t=l.split()
        for s,m in SC:
            if len(t)>7 and "/"+s in t[4]: C.add(tuple(np.round([float(t[0])*m,float(t[1])*m,float(t[2])*m,int(t[3])*m],1)))
C=np.array(sorted(C)); print(len(C),"taught crops on this scroll, tops up to z",round((C[:,0]+C[:,3]).max()),"; the judge's points from z",round(P[:,0].min()),"to",round(P[:,0].max()))
hi=np.maximum(P.max(0),(C[:,:3]+C[:,3:]).max(0)); G=np.ones((np.ceil(hi/q)+1).astype(int),bool)
for c in C: a=np.floor(c[:3]/q).astype(int); b=np.ceil((c[:3]+c[3])/q).astype(int); G[tuple(slice(max(x,0),y) for x,y in zip(a,b))]=False
D=nd.distance_transform_edt(G)*q*um/1000; k=np.floor(P/q).astype(int); d=D[k[:,0],k[:,1],k[:,2]]; print("straight distance, mm: quantiles",np.round(np.quantile(d,[0,.1,.25,.5,.75,.9,1]),1))
z1=int(P[:,0].max()/q)+1; last=np.zeros(G.shape[1:],"f4"); h=np.full(len(P),999.,"f4"); o=np.argsort(k[:,0],kind="stable"); kz=k[o,0]; r=10000/um/q; over=sum(1 for c in C if c[0]+c[3]>P[:,0].min())
for z in range(z1):   # (the last taught height below, going up; sideways 10 mm)
    s=~G[z]
    if s.any(): last[nd.distance_transform_edt(~s)<=r]=(z+1)*q
    i=o[np.searchsorted(kz,z):np.searchsorted(kz,z+1)]
    if len(i): l=last[k[i,1],k[i,2]]; h[i]=np.where(l>0,np.maximum(P[i,0]-l,0)*um/1000,999)
print(over,"of the crops reach higher than the judge's lowest point"); print("height above the nearest taught ground below, within 10 mm sideways, mm: quantiles",np.round(np.quantile(h,[0,.1,.25,.5,.75,.9,1]),1))
for w,v,E in (("dist",d,(3,5,7.5,10,15,20,1e3)),("height",h,(3,5,10,15,20,25,1e4))):
    Z["turn"]=np.digitize(v,E).astype("u1"); Z["names"]=np.array([("%s under %g mm"%(w,E[0]) if i==0 else "%s %g to %g mm"%(w,E[i-1],E[i]) if E[i]<999 else "%s over %g mm"%(w,E[i-1])) for i in range(len(E))]+["-"]); np.savez_compressed(out[:-4]+"-"+w+".npz",**Z)
