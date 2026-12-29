"""airt.py DIR|BOX.npz N TMP: threshold between papyrus and air near a strip's surface: Otsu over the scan within 5 voxels of N random bits (24 x 24 nodes) of counted ground. AIRSCAN: another copy of the scan, for this only (q 8 is good enough here and a twentieth of the bytes)"""
import os; HOME=os.path.expanduser("~").replace(chr(92),"/")
import sys,os,io,json,tempfile,numpy as np; from scipy import ndimage as ndi
R=HOME+"/max-wt/atlas/tools"; sys.path[:0]=[R+"/atlas",R]
import strip,ct,ctypes; from zr import read
ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(),0x4000)
a,n,t=sys.argv[1],int(sys.argv[2]),sys.argv[3]; os.makedirs(t,exist_ok=True)
if a.endswith(".npz"): L,J=strip.unbox(open(a,"rb").read(),t); json.dump(J,open(t+"/strip.json","w")); S=strip.Strip(t); P=[q["row"] for c in L for q in c["t"]]
else: S=strip.Strip(a); P=[q["row"] for c in json.load(open(a+"/plan.json")) for q in c["t"] if q["a"]>.2]
J=S.J; u=ct.url(os.environ.get("AIRSCAN") or J["scan"]); d=t+"/ct"; os.makedirs(d,exist_ok=True); sh,c,_=ct.meta(u,d); G=np.random.default_rng(0); h=np.zeros(256,int); B=[]
for i in G.permutation(P)[:n]:
    x,g,q=S.cut(*divmod(int(i),1000000)); y0,x0=G.integers(0,68,2); s=np.s_[y0:y0+24,x0:x0+24]; k=(g[s]>=2)&(q[s]==0)
    if k.mean()<.5: continue
    p=x[s][k]*2.-.5; B.append((p,np.floor(p.min(0)).astype(int)-8,np.ceil(p.max(0)).astype(int)+9))
K=np.concatenate([np.stack(np.meshgrid(*[np.arange(l//c,(m-1)//c+1) for l,m in zip(lo,hi)],indexing="ij"),-1).reshape(-1,3) for _,lo,hi in B if (hi-lo).max()<400]); ct.get(u,d,K)
for p,lo,hi in B:
    if (hi-lo).max()>=400: continue
    v=read(d,*map(int,lo),*map(int,hi-lo)); m=np.zeros(v.shape,bool); q=np.rint(p-lo).astype(int); m[tuple(q.T)]=True; m=ndi.distance_transform_edt(~m)<=6; h+=np.histogram(v[m],256,(0,256))[0]
f=h.astype(float); f[0]=0; x=np.arange(256); w=f.cumsum(); z=(f*x).cumsum(); T=int(np.argmax((z[-1]*w/w[-1]-z)**2/np.maximum(w*(w[-1]-w),1))); print(J["scroll"],len(B),"bits; Otsu",T,"mean below %.0f above %.0f, share below %.2f"%((f*x)[:T+1].sum()/f[:T+1].sum(),(f*x)[T+1:].sum()/f[T+1:].sum(),f[:T+1].sum()/f.sum()))
