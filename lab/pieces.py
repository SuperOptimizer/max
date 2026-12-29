# areas of the pieces of ink on hand-made labels, a piece counted once: percentiles by set
import sys,os,glob,numpy as np
sys.path.insert(0,"tools"); import hlabels; from scipy import ndimage as ndi; from concurrent.futures import ProcessPoolExecutor
def one(d): c=hlabels.Canvas(d); f=max(1,round(9.4/c.pxum)); i=(c.ink&c.vou)[::f,::f]; L,n=ndi.label(i,np.ones((3,3))); return np.bincount(L.ravel())[1:]*(c.pxum*f/1000)**2
if __name__=="__main__":
    al=[]
    for z in sys.argv[1:]:
        with ProcessPoolExecutor(4) as e: v=np.concatenate(list(e.map(one,sorted(d.rstrip("/\\") for d in glob.glob(z+"/*/")))))
        al.append(v); print(z.split("/")[-1],len(v),"pieces; mm2 at 1 2 5 10 25 50%:",np.percentile(v,(1,2,5,10,25,50)).round(3))
    for lo in (.02,.05,.1): w=np.concatenate([a[a>lo] for a in al]); print('without crumbs under',lo,len(w),np.percentile(w,(1,2,5,10,25)).round(3),*[np.percentile(a[a>lo],(1,5)).round(2) for a in al])
    v=np.concatenate(al); print("all",len(v),np.percentile(v,(1,2,5,10,25,50)).round(3))
