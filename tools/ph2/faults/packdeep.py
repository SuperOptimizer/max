"""packdeep.py OUTDIR: deep/ and pts/ of some scans in one file each (dp-SET.SCAN.npz: places, normals, the 2.4 um net layer by layer, the three teachers, the window), for unclear.py on another machine"""
import sys
import glob,os,numpy as np
S=("P139r.20260102150214","P1667.20251217075048","PHerc1756p.20261205132653","P139r.20261223220525"); W={}
for l in open("windows.tsv"): f=l.rstrip().split("\t"); W[f"{f[1]}.{f[0]}"]=f
for s in S:
    P=[];N=[];A=[];K=[];w=[]
    for f in sorted(glob.glob(f"deep/{s}.*.npz")):
        k=os.path.basename(f)[:-4]; d=np.load(f); p=np.load(f"pts/{k}.npz")
        if "n24" not in d: continue
        if not P: print(s,W[k][:4],{x:(p[x].shape,p[x].dtype) for x in p.files},{x:d[x].shape for x in d.files})
        P.append(p["pos"].astype(np.float32)); N.append(d["normal"]); A.append(d["n24"]); K.append(np.stack([p["v3"],p["v4"],p["st"]]).astype(np.float32)); w.append(np.full(len(p["pos"]),len(w)))
    if P: np.savez_compressed(f"{sys.argv[1]}/dp-{s}.npz",pos=np.concatenate(P),n=np.concatenate(N),a=np.concatenate(A,1),t=np.concatenate(K,1),w=np.concatenate(w)); print(s,len(P),"windows",sum(map(len,P)),"points")
