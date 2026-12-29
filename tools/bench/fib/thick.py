"""thick.py A B STEP: the back of the sheet on cuts every STEP rows, thick/A.npz: T, how thick (voxels), A, how clear the air behind; a value a half mm [cuts][..]; before that mass.py: how much papyrus lies between a turn's written side and the next turn's, on cuts every STEP rows: mass/A.npz: M (sum of grey over air, by voxel), T (thickness of the first papyrus up to a gap), G (a gap of 3 voxels and more before the next turn: share), H (way), one value a mm; [cuts][mm]"""
import sys, os, subprocess, numpy as np
from scipy.ndimage import gaussian_filter, uniform_filter1d
h,w=2768,133039; A,B=int(sys.argv[1]),min(int(sys.argv[2]),w); W13=13; LO,HI=-8,48; AIR,HALF=52.,75.; STEP=int(sys.argv[3]); ROWS=list(range(60,2720,STEP)); from back import back
X=np.memmap("s.xyz.f4","f4","r",shape=(h,w,3)); a,b=max(A-24,0),min(B+24,w); n=f"thick/t{A}"; O=[]; D=np.arange(LO,HI,2)/2; cen=np.nanmedian(X[::97,:4000:41],(0,1))[1:]
def sm(x,s):
    ok=np.isfinite(x[...,:1]); k=gaussian_filter(ok.astype("f4"),s+(0,)); return gaussian_filter(np.where(ok,x,0),s+(0,))/np.maximum(k,1e-3)
for r in ROWS:
    p=np.asarray(X[r-10:r+11,a:b]).astype("f4"); s=sm(p,(3,4)); gr=np.gradient(s,axis=0)[10]; gc=np.gradient(s,axis=1)[10]; N=np.cross(gr,gc); N/=np.linalg.norm(N,axis=1)[:,None]+1e-9; q=p[10]
    if np.nanmedian(((q[:,1:]-cen)*N[:,1:]).sum(1))<0: N=-N
    O+=[(q[None]+D[:,None,None]*N[None])[:,A-a:B-a],np.full((4,B-A,3),np.nan,"f4")]
S=np.concatenate(O).astype("f4"); S.tofile(n+".xyz.f4"); np.where(np.isfinite(S[...,0]),3,0).astype("u1").tofile(n+".g.u8"); open(n+".txt","w").write(f"{S.shape[0]} {S.shape[1]} 0 0 4.0\n"); H2=2*S.shape[0]; del S,O
subprocess.run(["max/out/mend","draw",n,"ct.zarr/0",n+".pic.u8","8","-2","2"],check=True,env=dict(os.environ,MEND_GB="2"))
P=np.memmap(n+".pic.u8","u1","r",shape=(H2,2*(B-A))); sp=np.load("space.npz")["S"]; nd=HI-LO; W2=2*(B-A); j=np.arange(W2)/2+A; T=np.zeros((len(ROWS),W2),"u1"); V=np.zeros((len(ROWS),W2),"u1"); from concurrent.futures import ThreadPoolExecutor
def part(k):
    I=range(k,min(k+12,len(ROWS))); G=np.stack([P[i*(nd+8):i*(nd+8)+nd] for i in I]); way=np.stack([np.interp(j/13-.5,np.arange(sp.shape[1]),np.nan_to_num(sp[min(ROWS[i]//16,172)],nan=99))*2 for i in I]); b,a=back(G,LO,way); ok=(G[:,2:-3]>0).all(1); T[I.start:I.stop]=np.where(ok,b,0); V[I.start:I.stop]=np.where(ok,1+(a*100).clip(0,100),0)
for k in range(0,len(ROWS),12): part(k)
np.savez_compressed(f"thick/{A}.npz",rows=ROWS,T=T,A=V)
for e in (".xyz.f4",".g.u8",".txt",".pic.u8"): os.remove(n+e)
print(A,"done",np.median(T[T>0]),flush=True)
