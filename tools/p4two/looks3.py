"""looks3.py N: how different do Paris 4's three scans look on the same papyrus? N cubes of 128^3 at 2.4 um, at matched places with ink of the map (over .5 in 1 % of the papyrus or more), all three read between their voxels (the first half a voxel off, so that none is sharper for it).
Greys of papyrus and of air; the map's ink against blank papyrus of the same cube; signal and noise by wavelength from the three crossed spectra (what two scans share is papyrus: S_A = |AB| |AC| / |BC|)"""
import os,sys,numpy as np; sys.argv=[sys.argv[0]]+sys.argv[1:]; N=int(sys.argv[1]); sys.path.insert(0,"/root/two"); src=open("/root/two/render3.py").read(); g={}; a=sys.argv; exec(src.split("r0,r1,c0,c1=")[0],g); vb,Vol,MAP,P=g["vb"],g["Vol"],g["MAP"],g["P"]; exec("import numpy as np\n"+src[src.index("def tri"):src.index("B=64;")],g); tri=g["tri"]; from field import Field; from concurrent.futures import ThreadPoolExecutor
R=np.loadtxt("w/r137.tsv"); R=R[(R[:,6]>.6)&(R[:,10]>.5)]; R=R[np.random.default_rng(7).permutation(len(R))]; F1,F2=Field("w/f137.npz"),Field("w/f1.npz"); V=[(Vol(P+"20260411134726-2.400um-0.2m-78keV-masked.zarr",0),lambda q:q),(Vol(P+"20260323153942-2.400um-0.2m-137keV-masked.zarr",0),F1.to),(Vol(P+"20260608103018-1.129um-0.2m-78keV-masked.zarr",1),lambda q:(F2.to(q)+.5)/2-.5),(vb.Vol(MAP,0),lambda q:(q+.5)/2-.5)]; S=128
G=np.stack(np.meshgrid(*[np.arange(S)]*3,indexing="ij"),-1).reshape(-1,3)-S/2+.5
def one(r):
    q=G+np.round(r[2:5]); m=tri(V[3][0],V[3][1](q)).reshape((S,)*3); c=[tri(v,f(q)).reshape((S,)*3) for v,f in V[:3]]; pap=np.all([x>60 for x in c],0); return m,c,((m>127)&pap).sum()/max(pap.sum(),1),r
O=[]
with ThreadPoolExecutor(16) as E:
    for i in range(0,len(R),32):
        O+=[o for o in E.map(one,R[i:i+32]) if o[2]>=.01]
        if len(O)>=N: break
O=O[:N]; print(len(O),"cubes with ink, of",min(i+32,len(R)),"looked at"); nm=["78 keV","137 keV","1.129 um at 2.26"]
k=np.fft.fftfreq(S)[:,None,None]**2+np.fft.fftfreq(S)[None,:,None]**2+np.fft.rfftfreq(S)[None,None]**2; k=np.sqrt(k); ed=np.array([1/128,1/40,1/20,1/12,1/8,1/6,1/4,1/3,.5]); b=np.digitize(k,ed); hw=np.hanning(S+2)[1:-1]; w=hw[:,None,None]*hw[None,:,None]*hw[None,None]; X=np.zeros((3,3,10),complex); T=[]
auc=lambda p,q: (lambda h1,h2:((np.cumsum(h2)-h2*.5)*h1).sum()/h1.sum()/h2.sum())(np.histogram(p,256,(0,256))[0].astype(float),np.histogram(q,256,(0,256))[0].astype(float))
for m,c,f,r in O:
    ink=m>127; bl=m<13; pap=np.all([x>60 for x in c],0); near=np.zeros_like(ink); 
    for s in range(3):
        for d in (-6,6): near|=np.roll(ink,d,s)
    A=[np.fft.rfftn((x-x.mean())*w) for x in c]
    for i in range(3):
        for j in range(3): X[i,j]+=np.bincount(b.ravel(),(A[i]*np.conj(A[j])).real.ravel(),10)
    T.append([[x[pap].mean(),x[pap].std(),x[~pap].mean(),x[pap&ink].mean()-x[pap&bl].mean(),auc(x[pap&ink],x[pap&bl]),x[pap&ink].mean()-x[pap&bl&near].mean()] for x in c])
T=np.array(T); print("scan\tpapyrus' grey\tits spread\tthe rest\tink less blank, in spreads\tink above blank (.5: chance)\tless blank papyrus beside the ink, in spreads")
for i in range(3): t=T[:,i]; e=lambda v:f"{v.mean():.2f} +- {v.std()/len(v)**.5:.2f}"; print(nm[i],f"{t[:,0].mean():.0f}",f"{t[:,1].mean():.1f}",f"{t[:,2].mean():.0f}",e(t[:,3]/t[:,1]),f"{t[:,4].mean():.3f} +- {t[:,4].std()/len(t)**.5:.3f}",e(t[:,5]/t[:,1]),sep="\t")
X=X.real; print("wavelength um\t"+"\t".join(f"{n}: noise's share, signal's power against 78 keV's" for n in nm))
for q in range(1,9):
    s=[X[i,(i+1)%3,q]*X[i,(i+2)%3,q]/X[(i+1)%3,(i+2)%3,q] for i in range(3)]; print(f"{2.4/ed[q]:.0f} to {2.4/ed[q-1]:.0f}",*[f"{1-s[i]/X[i,i,q]:.2f}  {s[i]/s[0]*(T[:,0,1].mean()/T[:,i,1].mean())**2:.2f}" for i in range(3)],sep="\t")
print("correlation of the cubes",*[f"{nm[i]} - {nm[j]}: {X[i,j,1:].sum()/np.sqrt(X[i,i,1:].sum()*X[j,j,1:].sum()):.3f}" for i,j in ((0,1),(0,2),(1,2))]); print("LOOKSDONE")
