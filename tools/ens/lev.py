# the mean of V3 and V4 at the quantiles where the mean of all three has its levels .26 and .71 (reading order; every 3rd pixel each way)
import os; import glob,numpy as np
from concurrent.futures import ProcessPoolExecutor
R=os.path.expanduser("~/labels/out/maps3/")
def one(a):
    f,x=a; q=np.load(f); a,b,c=[q[k+x][::3,::3].astype(np.uint16) for k in ("v3","v4","st")]; ok=(a>0)&(b>0)&(c>0); a,b,c=a[ok],b[ok],c[ok]
    return f.replace("\\","/").split("/")[-2],np.bincount(a+b+c,minlength=766),np.bincount(a+b,minlength=511)
if __name__=="__main__":
    J=[(f,x) for s,x in (("P139r","r"),("P172",""),("P172b",""),("P1667","r"),("P9b","r"),("P1447","r"),("P814","r")) for f in sorted(glob.glob(R+s+"/*.npz")) if ".tmp" not in f]; H={}
    with ProcessPoolExecutor(6) as e:
        for s,h3,h2 in e.map(one,J): x=H.setdefault(s,[0,0]); x[0]=x[0]+h3; x[1]=x[1]+h2
    H["ALL"]=[sum(v[0] for v in H.values()),sum(v[1] for v in H.values())]
    for s,(h3,h2) in H.items():
        c3,c2=np.cumsum(h3)/h3.sum(),np.cumsum(h2)/h2.sum(); r=[]
        for p in (.26,.71): z=np.interp((p*254+1)*3,np.arange(766),c3); r.append((z,(np.interp(z,c2,np.arange(511))/2-1)/254))
        print("%-6s .26 is quantile %.3f -> %.3f; .71 is %.4f -> %.3f"%(s,r[0][0],r[0][1],r[1][0],r[1][1]),flush=True)
