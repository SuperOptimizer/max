"""cleanlook.py ANNDIR NINEDIR FIRST NAME ..: the judges that are clean, saves against FIRST (pic-NAME.npz of annlook.sh and ninelook.sh): a drawn place on PHerc1447, the place itself (its rim of 6 mm is taught ground), and the nine test places (untaught from part 4 of the long run on, taught before). Order of the readers' ink (mean .52 and more) over their blank (under .30); errors by blocks of 2.4 mm, paired. lettersF, nineF: read on the written side alone, -4 to 0 voxels along the normal (ptspic.py's NAMEF_j; leads from the look at 187,500 on), the others the largest of -4 to 4. Agreement with the 2D readers, no proof of ink. A line each: "CLEAN letters|nine NAME value less FIRST d +- e" """
import sys,os,numpy as np; from scipy.stats import rankdata
def auc(v,y): n=y.sum(); m=len(y)-n; return (rankdata(v)[y].sum()-n*(n+1)/2)/(n*m) if n and m else np.nan
def read(D,N,rim,F):
    T=[];V=[];B=[]; Z=[np.load(f"{D}/pic-{n}.npz") for n in N]
    for j in range(20):
        if f"tea_{j}" not in Z[0]: break
        t=Z[0][f"tea_{j}"]; h,w=t.shape; q=np.zeros(t.shape,bool); q[rim:h-rim:2,rim:w-rim:2]=True; t=(t.astype("f4")-1)/254; q&=(t>=0)&((t>=.52)|(t<.30))
        for z in Z: q&=z[f"now{F}_{j}"]>0
        y,x=np.nonzero(q); T.append(t[q]>=.52); V.append(np.stack([z[f"now{F}_{j}"][q] for z in Z]).astype("f4")); B.append(j*10**6+y//70*1000+x//70)
    return np.concatenate(T),np.concatenate(V,1),np.unique(np.concatenate(B),return_inverse=True)[1]
a,b,*N=sys.argv[1:]
for nm,D,rim,F in (("letters",a,174,""),("nine",b,0,""),("lettersF",a,174,"F"),("nineF",b,0,"F")):
    M=[n for n in N if os.path.exists(f"{D}/pic-{n}.npz") and f"now{F}_0" in np.load(f"{D}/pic-{n}.npz").files]
    if len(M)<2 or M[0]!=N[0]: print("CLEAN",nm,"not read"); continue
    y,V,G=read(D,M,rim,F); I=np.argsort(G,kind="stable"); c=np.split(I,np.flatnonzero(np.diff(G[I]))+1); r=np.random.default_rng(1); f=[auc(v,y) for v in V]; E=[]
    for _ in range(100): k=np.concatenate([c[i] for i in r.integers(0,len(c),len(c))]); k=k[::max(1,len(k)//80000)]; E.append([auc(v[k],y[k]) for v in V])
    E=np.array(E); print("CLEAN %s %s %.3f, %d blocks, ink %.3f"%(nm,M[0],f[0],len(c),y.mean())); [print("CLEAN %s %s %.3f less %s %+.4f +- %.4f"%(nm,n,f[i],M[0],f[i]-f[0],np.nanstd(E[:,i]-E[:,0]))) for i,n in enumerate(M) if i]
