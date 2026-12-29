"""rows.py: rows of writing by a plain line profile. rows(p, um, seed): p a map (0..1, nan not read), pixels of UM um, rows down, the strip's length to the right. Marks (p > .5, blobs of .15 mm2 and more) are summed along lines tilted by -4..4 degrees, the profile minus its mean over 12 mm, its autocorrelation; the highest peak between 3 and 8 mm is the rows' distance, its height the strength. By chance: the same blobs, each moved up or down by up to 4 mm by lot, 200 times: how often as strong. Returns distance mm, strength, share by chance, tilt, stroke height (the middle of the blobs' heights that are 2 mm and more) and the mark's share of the ground"""
import numpy as np,scipy.ndimage as ndi
def prof(y,x,w,H,W,tl,s):
    q=[]
    for t in tl: q.append(np.bincount(np.clip(np.rint(y-(x-W/2)*np.tan(np.radians(t))),0,H-1).astype(int),w,H))
    return ndi.gaussian_filter1d(np.array(q,"f8"),.25/s,axis=1)
def ac(P,R,s):   # R: ground read a line; the profile as a share of it
    d=P/np.maximum(R,R.max()*.2)*(R>R.max()*.2); k=(R>R.max()*.2).astype("f8"); g=12/s/2.355; m=ndi.gaussian_filter1d(d,g,axis=1)/np.maximum(ndi.gaussian_filter1d(k,g,axis=1),1e-6); d=(d-m)*k; n=P.shape[1]; F=np.fft.rfft(d,2*n,axis=1); A=np.fft.irfft(np.abs(F)**2,axis=1)[:,:n]; Fk=np.fft.rfft(k,2*n,axis=1); N=np.fft.irfft(np.abs(Fk)**2,axis=1)[:,:n]; return A/np.maximum(A[:,:1],1e-12)*N[:,:1]/np.maximum(N,N[:,:1]*.25)
def peak(A,s):
    a,b=int(3/s),int(8/s); b=min(b,A.shape[1]-1); Q=A[:,a:b]; m=np.zeros_like(Q,bool); m[:,1:-1]=(Q[:,1:-1]>=Q[:,:-2])&(Q[:,1:-1]>=Q[:,2:]); Q=np.where(m,Q,-1); i=np.unravel_index(Q.argmax(),Q.shape); return Q[i],(a+i[1])*s,i[0]
def rows(p,um,seed=1,n=200,tl=np.arange(-4,4.1,.5),step=None):
    k=max(1,int(round(60/um))) if step is None else step; H,W=p.shape[0]//k*k,p.shape[1]//k*k; q=p[:H,:W].reshape(H//k,k,W//k,k); ok=np.isfinite(q); r=ok.mean((1,3))>.5; q=np.where(ok,q,0).sum((1,3))/np.maximum(ok.sum((1,3)),1); s=um*k*1e-3; H,W=q.shape
    m=(q>.5)&r; L,c=ndi.label(m,np.ones((3,3))); 
    if not c: return None
    a=np.bincount(L.ravel())[1:]; keep=np.flatnonzero(a*s*s>=.15)+1
    if len(keep)<6: return None
    m=np.isin(L,keep); y,x=np.nonzero(m); l=L[y,x]; O=ndi.find_objects(L); h=np.array([(O[i-1][0].stop-O[i-1][0].start)*s for i in keep]); h=h[h>=2]
    R=np.array([ndi.gaussian_filter1d(np.bincount(np.clip(np.rint(yy-(xx-W/2)*np.tan(np.radians(t))),0,H-1).astype(int),minlength=H).astype("f8"),.25/s) for yy,xx in [np.nonzero(r)] for t in tl]); one=np.ones(len(y)); best=peak(ac(prof(y,x,one,H,W,tl,s),R,s),s); G=np.random.default_rng(seed); hi=0
    for _ in range(n): d=np.rint(G.uniform(-4,4,c+1)/s); hi+=peak(ac(prof(y+d[l],x,one,H,W,tl,s),R,s),s)[0]>=best[0]
    return dict(mm=round(best[1],2),strength=round(float(best[0]),3),chance=round((hi+1)/(n+1),3),tilt=float(tl[best[2]]),height=round(float(np.median(h)),2) if len(h) else None,marks=round(float(m.sum()/r.sum()),4),blobs=len(keep))
if __name__=="__main__":
    import os; os.chdir(os.path.expanduser("~/inkgen/atlas")); f=lambda v:np.where(v>0,(v.astype("f4")-1)/254,np.nan)
    z=np.load("strips/place/A-v5.npz"); c0,c1,r0,r1=z["where"]; print("V5",z["where"],z["r"].shape)
    for a,b in ((11560,11940),(11940,12320),(12320,12680),(11560,12680)):
        for o in ("r","f"): print(a,b,"order",o,rows(f(z[o][:,(a-c0)*8:(b-c0)*8]),8.64),flush=True)
    M=np.load("strips/place/mean-core.npy").astype("f4"); M=np.where(M>0,(M-1)/254,np.nan) if np.nanmax(M)>2 else M; g=8*8.64/9.362; print("mean of three",M.shape)
    for a,b in ((11560,11940),(11940,12320),(12320,12680),(11560,12680)): print(a,b,rows(M[:,int((a-11560)*g):int((b-11560)*g)],9.362),flush=True)
