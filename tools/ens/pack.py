# pack.py IN OUT [SET.SCAN...]: ens2.py's folders small: the maps only where nodes are kept, in steps of 4 of 254, the nodes to 1/8 voxel, lzma
import glob,os,sys,lzma,numpy as np
from concurrent.futures import ProcessPoolExecutor
from scipy import ndimage as ndi
def one(a):
    f,o=a
    if os.path.exists(o): return os.path.getsize(o)
    q=np.load(f); p=q["p"]; m=q["m"]; r=q["at"]; ok=np.isfinite(p[...,0]); z=np.where(ok[...,None],np.rint(np.nan_to_num(p)*8)+1,0).astype(np.int32); H,W=m.shape
    iy=np.clip((((np.arange(H)+r[0]+.5)*r[2]-.5)/r[5]-r[3]).round().astype(int),0,ok.shape[0]-1); ix=np.clip((((np.arange(W)+r[1]+.5)*r[2]-.5)/r[5]-r[4]).round().astype(int),0,ok.shape[1]-1); k=ndi.binary_dilation(ok,iterations=2)[iy][:,ix]; v=np.where(k&(m>0),(m//4)*4+2,0).astype(np.uint8)
    c=lambda b: np.frombuffer(lzma.compress(b,preset=1),np.uint8); os.makedirs(os.path.dirname(o),exist_ok=True); np.savez(o+".t.npz",at=r,ps=np.array(p.shape),ms=np.array(m.shape),pz=c(np.diff(z,axis=1,prepend=0).transpose(2,0,1).tobytes()),mz=c(v.tobytes())); os.replace(o+".t.npz",o); return os.path.getsize(o)
if __name__=="__main__":
    I,O=sys.argv[1:3]; Y=sys.argv[3:]; J=[(f,f"{O}/{os.path.relpath(f,I)}") for f in glob.glob(I+"/*/*.npz") if not Y or os.path.basename(os.path.dirname(f)) in Y]
    with ProcessPoolExecutor(6) as e: print(len(J),"sheets, %.0f MB"%(sum(e.map(one,J,chunksize=4))/1e6))
    for f in glob.glob(I+"/*/sheets.tsv"): open(f"{O}/{os.path.relpath(f,I)}","w",newline="\n").write(open(f).read())
