"""widen.py CROPS.lst OUT.lst N BOXES [SEED]: N windows of 1024^3 voxels of 2.4 um, each round a crop of 512^3 drawn from the list (so with its shares), moved into the scan where it would stand over an edge; none within 2.5 mm of a held-out box (near.py), none whose block needs a chunk at a scan's reserved end, no place twice (the last stretch of the long run)"""
import sys,os,re,json,numpy as np
H=os.path.dirname(os.path.abspath(__file__)); sys.path[:0]=[H,H+"/../ph2",H+"/.."]
import near
from reserved import table
src,out,N,B=sys.argv[1:5]; T=table(H+"/../../data/reserved.tsv"); B=near.boxes(B); r=np.random.default_rng(int((sys.argv+["43"])[5]) if len(sys.argv)>5 else 43); L=[l.split() for l in open(src)]; SH={}; W=[]; no=[0,0,0]; P={}
for i in r.permutation(len(L)):
    t=L[i]; ct,um=t[4],float(t[6] if len(t)==20 else re.search(r"-([0-9.]+)um",t[4])[1])
    if ct not in SH: j=ct+("/.zarray" if os.path.exists(ct+"/.zarray") else "/zarr.json"); SH[ct]=json.load(open(j))["shape"]
    s=int(np.ceil(2457.6/um*np.exp(.06)+23)//16*16)+64; c=np.array(t[:3],float)+int(t[3])/2; o=np.round(c-s/2).astype(int)//2*2; o=np.maximum(np.minimum(o,(np.array(SH[ct])-s-32)//2*2),32)
    if (o+s+32>np.array(SH[ct])).any(): no[0]+=1; continue
    m=re.search(r"20\d{12}",ct); b=None if m is None or re.search(r"/frag/frag[1-4]/",ct) else T[m[0]][1]
    if b is not None and ((int(o[0])+s+31)//128+1)*128>b/2**int(ct.split("/")[-1]): no[1]+=1; continue
    q=" ".join([*map(str,o),str(s),*t[4:]])
    if near.near(q,B): no[2]+=1; continue
    k=(ct,t[7] if len(t)==20 else "map")
    if any((np.abs(x-c)*um<1200).all() for x in P.get(k,())): continue
    P.setdefault(k,[]).append(c); W.append(q)
    if len(W)==int(N): break
open(out,"w").write("\n".join(W)+"\n"); print(len(W),"windows; left out: over an edge %d, at a reserved end %d, near a held-out box %d"%tuple(no))
