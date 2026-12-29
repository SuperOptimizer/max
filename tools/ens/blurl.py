"""blurl.py LIST OUT F:C..: LIST's places as tiles blurred by F voxels where the scan is finer than 5 um and by C voxels where it is coarser (0: as it is; the mask's zeros stay out), and OUT/F-fine.lst, OUT/C-coarse.lst: the same lines on the tiles (same labels) for first24 score"""
import sys,os,json,numpy as np; sys.path.insert(0,"/root/maxg/tools"); from zr import read; from scipy.ndimage import gaussian_filter1d as g1; from multiprocessing import Pool
lst,out=sys.argv[1:3]; SG=[tuple(float(x) for x in s.split(":")) for s in sys.argv[3:]]; L=[l.split() for l in open(lst)]; fine=[float(t[6])<5 for t in L]
def one(k):
    t=L[k]; o=[int(x) for x in t[:3]]; d=int(t[3]); v=read(t[4],*o,d,d,d).astype(np.float32); m=(v>0).astype(np.float32); full=m.min()>0
    for n,p in enumerate(SG):
        w=v; g=p[0 if fine[k] else 1]
        if g:
            f=lambda a: g1(g1(g1(a,g,0,truncate=3.5,mode="nearest"),g,1,truncate=3.5,mode="nearest"),g,2,truncate=3.5,mode="nearest"); w=f(v)
            if not full: w=np.where(m>0,w/np.maximum(f(m),1e-3),0)
            w=np.where(m>0,np.clip(w+.5,1,255),0)
        q=f"{out}/{n}/{d}/0/{k}/0"; os.makedirs(q,exist_ok=True); w.astype(np.uint8).tofile(q+"/0")
if __name__=="__main__":
    for n,p in enumerate(SG):
        for d in {int(t[3]) for t in L}:
            q=f"{out}/{n}/{d}/0"; os.makedirs(q,exist_ok=True); json.dump({"zarr_format":2,"shape":[d*len(L),d,d],"chunks":[d]*3,"dtype":"|u1","compressor":None,"fill_value":0,"order":"C","filters":None,"dimension_separator":"/"},open(q+"/.zarray","w"))
        F=[open(f"{out}/{n}-{x}.lst","w") for x in ("coarse","fine")]
        for k,t in enumerate(L):
            d=int(t[3]); A=np.array(t[8:20],float).reshape(3,4); s=np.array(t[:3],float)-[k*d,0,0]; A[:,3]+=A[:,:3]@s; F[fine[k]].write(" ".join([str(k*d),"0","0",str(d),f"{os.path.abspath(out)}/{n}/{d}/0",t[5],t[6],t[7]]+["%.12g"%x for x in A.ravel()])+"\n")
        [f.close() for f in F]
    print(sum(fine),"fine places,",len(L)-sum(fine),"coarse",flush=True)
    with Pool(4) as p: [0 for _ in p.imap_unordered(one,range(len(L)))]
    print("BLURDONE")
