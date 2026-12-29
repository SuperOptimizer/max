# mean2.py OUT SET[:rev|fwd|both] ...: the plain mean of the nets in an order, 2 x 2 pixels of 9.362 um as one: OUT/SET/SHEET.npz (rev, fwd: u8, 0 not read, else 1 + 254 p; full: the shape)
import glob,os,sys,numpy as np
from concurrent.futures import ProcessPoolExecutor
R=os.path.expanduser("~/labels/out/maps3/")
def one(a):
    f,o,w=a
    if os.path.exists(o): return 0
    q=np.load(f); d={}
    for s,x in (("fwd",""),("rev","r")):
        if s not in w: continue
        V=[q[k+x] for k in ("v3","v4","st") if k+x in q.files]; ok=np.all([v>0 for v in V],0); H,W=ok.shape; h,k=(H+1)//2,(W+1)//2; pad=((0,2*h-H),(0,2*k-W))
        m=np.pad(np.where(ok,(sum(v.astype(np.float32) for v in V)/len(V)-1)/254,0),pad).reshape(h,2,k,2).sum((1,3)); n=np.pad(ok,pad).reshape(h,2,k,2).sum((1,3)); d[s]=np.where(n>1,1+np.rint(254*m/np.maximum(n,1)),0).astype(np.uint8)
    os.makedirs(os.path.dirname(o),exist_ok=True); np.savez_compressed(o+".tmp.npz",full=np.array(ok.shape),nets=len(V),**d); os.replace(o+".tmp.npz",o); return os.path.getsize(o)
if __name__=="__main__":
    O=sys.argv[1]; J=[]
    for s in sys.argv[2:]:
        s,w=(s.split(":")+["both"])[:2]; w=("fwd","rev") if w=="both" else (w,); J+=[(f,f"{O}/{s}/{os.path.basename(f)}",w) for f in sorted(glob.glob(R+s+"/*.npz")) if ".tmp" not in f]
    with ProcessPoolExecutor(7) as e: print(len(J),"sheets, %.0f MB"%(sum(e.map(one,J,chunksize=2))/1e6),"MEANDONE",flush=True)
