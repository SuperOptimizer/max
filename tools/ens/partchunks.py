"""partchunks.py: the scan chunks (128^3) that crops' lines read, and a chunk's mean bytes on this machine (blocks on the disk by fetch.py's SCAN.done; 0 for what is no fetched scan)"""
import os,subprocess,numpy as np
K=1<<20; M={}
def need(L):
    s=set()
    for l in L:
        w=l.split("\t")[-1].split(); o=np.array([float(x) for x in w[:3]]).astype(int); d=int(w[3]); a=(np.maximum(o-32,0)//128).tolist(); e=((o+d+31)//128).tolist(); s.update((z*K+y)*K+x for z in range(a[0],e[0]+1) for y in range(a[1],e[1]+1) for x in range(a[2],e[2]+1))
    return s
def per(p):
    if p not in M:
        v,l=os.path.dirname(p),os.path.basename(p); f=v+(".done" if l=="0" else f".{l}.done")
        M[p]=int(subprocess.run(["du","-s","-B1",p],capture_output=True,text=True).stdout.split()[0])/max(len(np.unique(np.loadtxt(f,np.int64,ndmin=2),axis=0)),1) if p.startswith("/root/scans") and os.path.exists(f) else 0
    return M[p]
