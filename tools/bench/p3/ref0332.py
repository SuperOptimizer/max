"""PHerc0332, development slab: the fit field's turns along rays against the published field, the sync, uw field, uw sheets"""
import numpy as np,subprocess,os,json
Z0,NT,NR=616,1024,601; U=np.loadtxt("../data/umb/ref.txt"); sh=json.load(open("../data/fit0332/sp/zarr.json"))["shape"]; r=3.*np.arange(NR); th=2*np.pi*np.arange(NT)/NT; c,s=np.cos(th)[:,None],np.sin(th)[:,None]
F={k:np.load(f,mmap_mode="r") for k,f in dict(published="../data/full/S1222.npy",sync="../data/full/Ssync.npy",field="../data/full/Sfield.npy",sheets="../data/phi/E5120.npy").items()}; A={k:[] for k in F}; R=[]
for z in range(5160,6120,64):
    P={}
    for k in("sp","t1","t2","t5"):
        subprocess.run(["out/uw.exe","box","../data/fit0332/"+k,str(z//2),"0","0","1",str(sh[1]),str(sh[2]),"../tmp/r.box"],check=True,stdout=subprocess.DEVNULL); P[k]=np.fromfile("../tmp/r.box",np.uint8).reshape(sh[1:])
    cy,cx=(np.interp(z,U[:,0],U[:,k]) for k in(1,2)); y,x=np.rint((cy+r*s)/2).astype(int),np.rint((cx+r*c)/2).astype(int); ok=(y>=0)&(x>=0)&(y<sh[1])&(x<sh[2]); y,x=y.clip(0,sh[1]-1),x.clip(0,sh[2]-1); g=lambda k:P[k][y,x]/255.; m=ok&(P["sp"][y,x]>0)
    n=np.sqrt(np.clip(s*s*g("t1")+c*c*g("t2")+2*s*c*(g("t5")-.5),0,1)); R.append(np.where(m,4/np.maximum(P["sp"][y,x],1.)*n,np.nan)); q=(z-Z0)//8
    for k in F: A[k].append(np.array(F[k][q]))
R=np.stack(R); print("cells",np.isfinite(R).mean())
for W in(15,30):
    n=(558-34)//W; w=lambda D:D[:,:,34:34+n*W].reshape(*D.shape[:2],n,W).sum(3); T0=3*w(R)
    for k in F:
        T=w(np.diff(np.stack(A[k]),axis=2)); m=np.isfinite(T0)&(T0>.5)&np.isfinite(T); q=T[m]/T0[m]; print(3*W,"voxels",k,"windows",m.sum(),"p50 %.3f lost %.3f added %.3f"%(np.median(q),(q<.75).mean(),(q>1.25).mean()),"mean turns %.2f / %.2f"%(T[m].mean(),T0[m].mean()))
