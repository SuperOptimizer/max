"""netmean.py: means of the nets' probabilities, window by window (av/NET/SCAN/K.0.0.u8, 128 + 16 logits; 0: no scan), then whyr.py's records and unseen.py's table against the first net alone"""
import os,glob,subprocess,shutil,numpy as np
from multiprocessing import Pool
S=[("now",),("armC",),("l1-20000",),("m-9000",),("pr-B",),("now","armC"),("now","l1-20000"),("now","l1-50000"),("now","m-9000"),("now","pr-B"),("now","armC","m-9000"),("now","armC","l1-20000")]
V=np.r_[0,1/(1+np.exp(-(np.arange(1,256)-128)/16))].astype(np.float32)
def f(j):
    s,p=j; X=[np.fromfile(f"av/{n}/{p}",np.uint8) for n in s]; m=np.clip(sum(V[x] for x in X)/len(X),1e-6,1-1e-6); y=np.clip(np.rint(128+16*np.log(m/(1-m))),1,255).astype(np.uint8); y[X[0]==0]=0; q="av/"+"+".join(s)+"/"+p; os.makedirs(os.path.dirname(q),exist_ok=True); y.tofile(q)
if __name__=="__main__":
    B=[]
    with Pool(12) as P:
        for s in S:
            n="+".join(s); b=f"av/{n}.bin"; B.append(b)
            if os.path.exists(b): continue
            if len(s)>1: P.map(f,[(s,p[len(f"av/{s[0]}/"):]) for p in sorted(glob.glob(f"av/{s[0]}/*/*.u8"))],4)
            subprocess.run(["python3","whyr.py","rec","val.lst",f"av/{n}",b],check=True)
            if len(s)>1: shutil.rmtree(f"av/{n}")
    subprocess.run(["python3","/root/max/tools/ph1/unseen.py","--of","0306B,0343",*B],check=True)
