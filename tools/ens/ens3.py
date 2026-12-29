# ens3.py IN OUT [JOBS]: (on the machine) ens2.py's folders as soft3d.py takes them: OUT/SET.SCAN/{sheets/SHEET/{x,y,z}.tif + meta.json, maps/SHEET.npz (m, mr: the same map at 9.362 um)}, order.tsv
import os,sys,json,glob,lzma,numpy as np,tifffile
from scipy import ndimage as ndi
from multiprocessing import Pool
def one(f):
    d,k=os.path.split(f); k=k[:-4]; o=f"{sys.argv[2]}/{os.path.basename(d)}"; q=np.load(f); z=np.cumsum(np.frombuffer(lzma.decompress(q["pz"].tobytes()),np.int64).reshape(3,*q["ps"][:2]).transpose(1,2,0),axis=1); p=np.where(z>0,(z-1)/8,np.nan).astype(np.float32); a0,b0,t,i0,j0,px,st=q["at"]; H,W=int(p.shape[0]*px),int(p.shape[1]*px); g=np.frombuffer(lzma.decompress(q["mz"].tobytes()),np.uint8).reshape(q["ms"]).astype(np.float32); on=(g>0).astype(np.float32)
    y=(np.arange(H)+i0*px+.5)/t-.5-a0; x=(np.arange(W)+j0*px+.5)/t-.5-b0
    def lin(v):
        yy=np.clip(y,0,v.shape[0]-1); xx=np.clip(x,0,v.shape[1]-1); a=np.minimum(yy.astype(int),v.shape[0]-2 if v.shape[0]>1 else 0); b=np.minimum(xx.astype(int),v.shape[1]-2 if v.shape[1]>1 else 0); u=(yy-a)[:,None]; w=(xx-b)[None]; a1=np.minimum(a+1,v.shape[0]-1); b1=np.minimum(b+1,v.shape[1]-1)
        return (v[a][:,b]*(1-u)+v[a1][:,b]*u)*(1-w)+(v[a][:,b1]*(1-u)+v[a1][:,b1]*u)*w
    n=lin(on); v=np.where(n>.5,np.rint(np.clip(lin(g*on)/np.maximum(n,1e-6),1,255)),0).astype(np.uint8)
    if os.path.exists(f"{o}/maps/{k}.npz"): return 0
    os.makedirs(f"{o}/sheets/{k}",exist_ok=True); os.makedirs(o+"/maps",exist_ok=True)
    for c,i in (("z",0),("y",1),("x",2)): tifffile.imwrite(f"{o}/sheets/{k}/{c}.tif",np.nan_to_num(p[...,i],nan=-1.).astype(np.float32))
    json.dump(dict(scale=[1/st,1/st]),open(f"{o}/sheets/{k}/meta.json","w")); np.savez_compressed(f"{o}/maps/{k}.npz",m=v,mr=v); return 1
if __name__=="__main__":
    F=glob.glob(sys.argv[1]+"/*/*.npz")
    with Pool(int((sys.argv+["10"])[3])) as e: print(sum(e.imap_unordered(one,F,chunksize=4)),"sheets")
    for d in glob.glob(sys.argv[1]+"/*/sheets.tsv"): o=f"{sys.argv[2]}/{os.path.basename(os.path.dirname(d))}"; open(o+"/order.tsv","w").write(open(d).read())
    print("ENS3DONE")
