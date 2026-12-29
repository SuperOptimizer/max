"""band.py ID OUT: beside clos.py's OUT/three-56um.npy: where down the strip the nets mark how much, over which heights of the scan, and how the three agree there; and from OUT/alone-*.npz how alike the nets' answers are, against the same answers laid 1 cm beside each other"""
import sys,json,glob,numpy as np,pyarrow.parquet as pq; from scipy import ndimage as ndi
I,O=sys.argv[1:3]; J=json.load(open(f"new/{I}/d/strip.json")); f=8*J["um"]/9.362; A=np.load(O+"/three-56um.npy"); px=6*9.362e-4; T,Z,L=[],[],[]
for p in glob.glob(f"strips/{I}/maps/*.parquet"):
    t=pq.read_table(p,columns=["top","left","height","z"]); T+=[a+h/2 for a,h in zip(t.column("top").to_pylist(),t.column("height").to_pylist())]; Z+=t.column("z").to_pylist(); L+=t.column("left").to_pylist()
T,Z,L=np.array(T)*9.362e-4,np.array(Z,float),np.array(L)*9.362e-4; c=np.polyfit(T,Z,1); print("rows",A.shape,"height cm %.1f; z of the scan = %.0f %+.1f a cm from the top (rest %.0f voxels rms)"%(A.shape[1]*px,c[1],c[0],np.std(Z-np.polyval(c,T))))
ok=A.all(0); m=((A.astype("f4")-1)/254>.5)&ok; z=m.sum(0); col=lambda a:slice(int(a/px),int(a and a/px+370/px)); x=slice(int(130/px),int(500/px)); s=int(.5/px)
print("130-500 cm from the core; from the top cm, z, read, V3 V4 Studio % over .5, of all marked: three, two, one alone")
for r in range(0,A.shape[1]-s,s):
    q=np.s_[r:r+s,x]; n=ok[q].sum()
    if n<.05*ok[q].size: continue
    u=(z[q]>0).sum(); print("%5.1f %6.0f %.2f  %5.1f %5.1f %5.1f   %.2f %.2f %.2f"%(r*px,np.polyval(c,r*px+.25),n/ok[q].size,*(100*m[i][q].sum()/n for i in range(3)),*((z[q]==k).sum()/max(u,1) for k in (3,2,1))))
print("the lowest 3 cm, by 20 cm along the strip: share marked by two or more nets"); 
for a in range(0,int(A.shape[2]*px),20):
    q=ok[:,int(a/px):int((a+20)/px)]; w=np.where(q.any(1))[0]
    if len(w)<50: continue
    e=np.where(q.mean(1)>.2)[0]; b=e[-1] if len(e) else w[-1]; v=np.s_[max(b-int(3/px),0):b,int(a/px):int((a+20)/px)]; v2=np.s_[max(b-int(9/px),0):max(b-int(5/px),1),int(a/px):int((a+20)/px)]; print(f"{a}:{(z[v]>1).sum()/max(ok[v].sum(),1):.3f}/{(z[v2]>1).sum()/max(ok[v2].sum(),1):.3f}",end="  ")
print()
for g in glob.glob(O+"/alone-*.npz"):
    d=np.load(g); p=d["p"].astype("f4"); k=d["ok"]; h=k.shape[0]; p=[ndi.gaussian_filter(np.where(k,q,0),2)/np.maximum(ndi.gaussian_filter(k.astype("f4"),2),1e-3) for q in p]; y=np.arange(h)*18.724e-4; sh=int(1/18.724e-4)
    for n,a,b in (("top to 10 cm",0,10),("below 11.5 cm",11.5,99)):
        r=np.where((y>=a)&(y<b))[0]
        if not len(r): continue
        r=slice(r[0],r[-1]+1); o=[]
        for i,j,t in ((0,1,"V3-V4"),(0,2,"V3-Studio"),(1,2,"V4-Studio")):
            e=k[r]; w=[np.corrcoef(p[i][r][e],p[j][r][e])[0,1]]; e2=k[r][:,sh:]&k[r][:,:-sh]; w.append(np.corrcoef(p[i][r][:,sh:][e2],p[j][r][:,:-sh][e2])[0,1]); o.append("%s %.2f (1 cm beside %.2f)"%(t,*w))
        q=[p[i][r][k[r]]>127 for i in range(3)]; print(g[-24:],n,"correlation",", ".join(o),"; over .5 %:",*("%.1f"%(100*v.mean()) for v in q),"; of V3's marks V4 has %.2f, Studio %.2f; of V4's Studio %.2f"%((q[0]&q[1]).sum()/q[0].sum(),(q[0]&q[2]).sum()/q[0].sum(),(q[1]&q[2]).sum()/q[1].sum()))
