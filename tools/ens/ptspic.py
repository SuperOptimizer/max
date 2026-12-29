"""ptspic.py OUT.npz PTS.npz NAME=MAP ..: a judge's points (turnjudge.py's) as pictures, 2 points a node: NAME_j the net's answer just as the score reads it, tea_j the readers' mean, for every column j; 0: no point (no papyrus, a dark patch, not read), else 1 + 254 p. rows_j: first row and first column, in nodes. NAMEF_j: the same read on the written side of the sheet alone, the largest of -4 to 0 voxels (the answer to ink peaks 2 to 1 voxels before the strip's surface, what lies behind it is the papyrus' weave: docs/ink-train.md, 28 December); NAMEB_j: inside the sheet, the largest of 2 to 7 voxels"""
import sys,os,numpy as np; from multiprocessing import Pool
src=open("/root/r0211/turnjudge.py").read(); i=src.index("def along(I)"); exec(src[src.index("import sys"):src.index("def sample")]); exec(src[i:src.index('if sys.argv[1]=="pts"')])
Z=np.load(sys.argv[2]); P,N,rc,T=Z["P"].astype(float),Z["n"].astype(float),Z["rc"],Z["turn"]; O=np.arange(-9,10)*.5; order=np.argsort(np.floor(P/192).astype(np.int64)@np.array([1<<40,1<<20,1]),kind="stable"); out={}
q=np.rint(rc*2-.5).astype(int)
def put(name,v):
    for j in np.unique(T): m=T==j; a=q[m]; lo=a.min(0); im=np.zeros(a.max(0)-lo+1,"u1"); im[tuple((a-lo).T)]=v[m]; out[f"{name}_{j}"]=im; out[f"rows_{j}"]=lo/2
put("tea",np.maximum(Z["t"],1))
for a in sys.argv[3:]:
    for e_,O in (("",np.arange(-9,10)*.5),("F",np.arange(-9,2)*.5),("B",np.arange(3,16)*.5)):
        n,d=a.split("="); G0=(d,P,N,O)
        with Pool(16) as e: R=e.map(along,np.array_split(order,256),chunksize=1)
        y=np.zeros(len(P),"f4"); s=np.zeros(len(P),bool); y[order],s[order]=(np.concatenate([r[k] for r in R]) for k in (0,1)); put(n+e_,np.where(s,np.maximum(np.rint(y),1),0).astype("u1"))
np.savez_compressed(sys.argv[1],**out); print("PTSPICDONE",{k:v.shape for k,v in out.items() if k[:3]=="tea"})
