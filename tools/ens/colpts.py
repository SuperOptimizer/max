# colpts.py: the ground of the columns of writing (class clear or parts, by eye) of PHerc0211 and 1447, every 4th node each way, voxels of the scan: for the list's kind "rows"
import os,csv,numpy as np
B=os.environ["STRIPS"]+"/"; out={}
for s in ("0211","1447"):
    T=list(csv.DictReader(open(B+s+"/columns.tsv"),delimiter="\t")); good=[int(t["column"]) for t in T if t["clear"].strip() in ("clear","parts")]
    f=B+s+"/points.npz"; k=None; import gc
    c=np.load(f)["col"]; q=np.isin(c,good); del c; rc=np.load(f)["rc"]; q&=(rc[:,0]%4==0)&(rc[:,1]%4==0); del rc; gc.collect(); p=np.load(f)["zyx"][q]; out["p"+s]=p.astype("i2"); print(s,good,len(p),flush=True); del p,q; gc.collect()
np.savez_compressed(os.environ["OUT"],**out)
