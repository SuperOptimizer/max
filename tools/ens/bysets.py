"""bysets.py LIST A.bin [B.bin ..]: first24 score's records of LIST by label set: the order of ink against blank papyrus in each (its own scan), the mean over the sets of a kind with its error, each net beside the first, paired by set. Labels made by hand and labels drawn over nets' maps are two kinds"""
import sys,os,collections,numpy as np
MAPS="0009b|0814|0841|0139|0846|0306b"   # (labels that a person drew over a net's map or cut out of one, or votes of nets, in whole or for the most part: docs/labels.md. By hand: infrared photographs, strokes of the pen, the organisers' of 1667)
D=np.dtype([("item","<i4"),("at","<i4",3),("h","<i4",(3,256))]); L=[l.split() for l in open(sys.argv[1])]; W={}
for t in L: W[tuple(int(x)+32 for x in t[:3])]=("teachers" if "/ens-" in t[7] or "atlas" in t[7] or __import__("re").search(r"-z\d+-y\d+-x\d+",t[7]) else "paris 4" if "p4-gp25" in t[7] else "over maps" if __import__("re").search(MAPS,t[7]) else "by hand",os.path.basename(t[7])[:-5])
A={}; F=sys.argv[2:]
for f in F:
    x=np.fromfile(f,D); x=x[x["item"]//1000==0]; S=collections.defaultdict(lambda: np.zeros((3,256)))
    for a,h in zip(x["at"],x["h"]): S[W[tuple(int(v) for v in a)]]+=h
    A[f]={k:(h[0]*(np.cumsum(h[1])-h[1]/2)).sum()/h[0].sum()/h[1].sum() for k,h in S.items() if h[0].sum()>200 and h[1].sum()>200}
K=sorted(set.intersection(*[set(a) for a in A.values()])); n=[os.path.basename(f)[:-4] for f in F]; print("%-10s %-32s"%("",""),*["%14s"%x[-14:] for x in n])
if "-v" in os.environ.get("V",""): [print("%-10s %-32s"%k,*["%14.3f"%A[f][k] for f in F]) for k in K]
for g in sorted({k[0] for k in K}):
    M=np.array([[A[f][k] for f in F] for k in K if k[0]==g]); d=M-M[:,:1]; print("%-10s %-32s"%(g,"mean of %d sets"%len(M)),*["%14.3f"%v for v in M.mean(0)]," less the first:",*["%+.3f+-%.3f"%(d[:,i].mean(),d[:,i].std(ddof=1)/len(M)**.5 if len(M)>1 else 0) for i in range(1,len(F))])
