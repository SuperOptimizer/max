# what letters look like on hand-made labels: at inked pixels, the share of ink in a window (Gaussian, sigma 2.1 mm), the half width of the stroke there (the greatest distance to its edge in 1 mm round), size of a patch of ink
import sys,os,glob,numpy as np
sys.path.insert(0,"tools"); import hlabels; from scipy import ndimage as ndi; from concurrent.futures import ProcessPoolExecutor
def one(d):
    c=hlabels.Canvas(d); f=max(1,round(37.45/c.pxum)); u=c.pxum*f/1000; H,W=(v//f*f for v in c.ink.shape); m=lambda a:a[:H,:W].reshape(H//f,f,W//f,f).mean((1,3)); a=m(c.ink&c.vou); p=m(c.vou)
    if a.sum()*u*u<2: return None
    s=2.1/u; G=lambda x:ndi.gaussian_filter(x.astype(np.float32),s,mode="constant"); q=G(a)/np.maximum(G(p),1e-3); full=G(p); i=a>.5; t=ndi.distance_transform_edt(i)*u; t=ndi.maximum_filter(t,int(2/u)|1); L,n=ndi.label(i,np.ones((3,3))); z=np.bincount(L.ravel())[L]*u*u; return os.path.basename(d),float(a.sum()*u*u/100),q[i&(full>.35)],2*t[i],z[i]
if __name__=="__main__":
    for z in sys.argv[1:]:
        D=[z] if os.path.exists(z+"/record.json") else sorted(d.rstrip("/\\") for d in glob.glob(z+"/*/"))
        with ProcessPoolExecutor(4) as e: R=[r for r in e.map(one,D) if r]
        P=(50,75,90,95,99); print(z,len(R),"canvases, ink %.1f cm2"%sum(r[1] for r in R))
        for k,n in ((2,"share of ink round an inked pixel"),(3,"stroke's full width, mm"),(4,"patch, mm2")): v=np.concatenate([r[k] for r in R]); len(v) and print("  ",n,"at 50 75 90 95 99%:",np.percentile(v,P).round(3))
