"""fragplace.py CT.zarr LABELS.zarr OUT.npz: do a fragment's labels lie on the ink its own scan shows? For a fragment that lies flat along one axis: the face as the labels have it, a height over the plane; the scan straightened along it, 17 voxels deep; then the order of ink above blank by the scan's brightness, in pairs of the same tile of .9 mm only
(.5: nothing; the error by tiles): by depth, and for the step over the face (1 voxel inside less 1 outside, smoothed by 5) in place, moved along the sheet, mirrored and by quarters; the same step in the air 5 to 7 voxels out must give .5. Taking a mean of the blank round about off instead does not: it gave ink .64 in open air. Processor only, up to 30 GB for fragment 2"""
import sys,os,json,numpy as np
from numcodecs import Zstd
from scipy import ndimage as ndi
Z=Zstd()
def vol(d):
    j=json.load(open(d+"/.zarray")); s=j["shape"]; c=j["chunks"]; V=np.zeros([-(-a//b)*b for a,b in zip(s,c)],np.uint8); sep=j.get("dimension_separator",".")
    for z in range(-(-s[0]//c[0])):
        for y in range(-(-s[1]//c[1])):
            for x in range(-(-s[2]//c[2])):
                f=f"{d}/{z}{sep}{y}{sep}{x}"
                if os.path.exists(f): b=open(f,"rb").read(); V[z*c[0]:(z+1)*c[0],y*c[1]:(y+1)*c[1],x*c[2]:(x+1)*c[2]]=np.frombuffer(Z.decode(b) if j["compressor"] else b,np.uint8).reshape(c)
    return V[:s[0],:s[1],:s[2]]
C,L=vol(sys.argv[1]),vol(sys.argv[2]); ax=int(np.argmin(C.shape)); C,L=np.moveaxis(C,ax,0),np.moveaxis(L,ax,0); D,H,W=C.shape
n,S1,S2,NI,NB=(np.zeros((H,W),np.float32) for _ in range(5))   # (layer by layer: whole arrays of it would take some 24 GB)
for d in range(D):
    l=L[d]; i=l>127; b=(l==1)|((l>2)&(l<14)); f=i|b|((l>13)&(l<128)); n+=f; S1+=f*np.float32(d); S2+=f*np.float32(d)**2; NI+=i; NB+=b
h=np.where(n>0,S1/np.maximum(n,1),np.nan); sd=np.sqrt(np.maximum(S2/np.maximum(n,1)-np.nan_to_num(h)**2,0)); ok=(n>0)&(n<14)&(sd<4)
ink=(NI*2>n)&ok; bl=ok&(NI==0)&(NB*2>n); del L; y,x=np.mgrid[:H,:W]; b=np.rint(np.nan_to_num(h)).astype(int)
below=np.mean([np.mean(C[np.clip(b+s*5,0,D-1),y,x][ok]) for s in (1,)]); above=np.mean(C[np.clip(b-5,0,D-1),y,x][ok]); s=1 if below>above else -1   # s: into the papyrus
T=np.arange(-8,9); P=np.stack([C[np.clip(b+s*t,0,D-1),y,x] for t in T]); cm=(9.36e-4)**2; print("axis of depth",ax,"shape",(D,H,W),"face known on %.0f %% of the plane, ink %.2f cm2 of it, blank %.2f; labels %.1f voxels deep"%(100*ok.mean(),ink.sum()*cm,bl.sum()*cm,n[ok].mean()),flush=True)
S=96; r=np.random.default_rng(0); V=P+r.random(P.shape).astype(np.float32)*1e-3; f="%.3f+-%.3f"
def order(v,I,B):
    y,x=np.nonzero(I|B); t=(y//S)*(W//S+1)+x//S; v=v[y,x]; i=I[y,x]; o=np.lexsort((v,t)); t,i=t[o],i[o]; e=np.flatnonzero(np.r_[True,t[1:]!=t[:-1],True]); A=[]
    for a,b in zip(e[:-1],e[1:]):
        k=i[a:b]; p,q=k.sum(),(~k).sum()
        if p>=150 and q>=150: c=np.cumsum(~k); A.append((c[k].sum()/(p*q),min(p,q)))
    if len(A)<4: return np.nan,np.nan
    A=np.array(A); z=r.integers(0,len(A),(400,len(A))); return (A[:,0]*A[:,1]).sum()/A[:,1].sum(),((A[z,0]*A[z,1]).sum(1)/A[z,1].sum(1)).std()
G=ndi.gaussian_filter; w=np.maximum(G(ok.astype(np.float32),5),1e-3); sm=lambda v: G(np.where(ok,v,0),5)/w; at=lambda t: V[t+8]; mv=lambda m,d: ndi.shift(m.astype(np.uint8),d,order=0).astype(bool)&ok
print("brightness by depth, + into the papyrus:"," ".join("%d:"%t+f%order(sm(at(t)),ink,bl) for t in (-8,-6,-4,-2,-1,0,1,2,3,4,6,8)),flush=True)
for nm,g,far in (("step over the face",sm(at(1)-at(-1)),(1,2,4,15,40,90)),("step in the air",sm(at(-5)-at(-7)),())):
    print(nm+": in place",f%order(g,ink,bl),flush=True)
    for a in far: z=[order(g,mv(ink,(a*p,a*q)),mv(bl,(a*p,a*q)))[0] for p,q in ((1,0),(-1,0),(0,1),(0,-1),(.7,.7),(-.7,.7),(.7,-.7),(-.7,-.7))]; print("   moved %2d voxels: %.3f (%.3f to %.3f in 8 directions)"%(a,np.mean(z),min(z),max(z)),flush=True)
    if far:
        print("   mirrored:"," ".join(nm+" "+f%order(g,ink[q]&ok,bl[q]&ok) for nm,q in (("left to right",np.s_[:,::-1]),("top to bottom",np.s_[::-1]),("both",np.s_[::-1,::-1]))),flush=True); cy,cx=(int(np.median(v)) for v in np.nonzero(ink)); Q=[]
        for q in (np.s_[:cy,:cx],np.s_[:cy,cx:],np.s_[cy:,:cx],np.s_[cy:,cx:]): m=np.zeros_like(ink); m[q]=1; Q.append(f%order(g,ink&m,bl&m))
        print("   by quarters:"," ".join(Q),flush=True)
np.savez_compressed(sys.argv[3],ink=ink,blank=bl,face=h,P=P)
