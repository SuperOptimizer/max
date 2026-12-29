"""few.py PACK: PACK/UNIT-few-c8.zarr: a quarter of each unit's training cells (whole clusters of 2^3 of them, by a seed), as UNIT-tr-c8.zarr"""
import sys,os,json,shutil,numpy as np
P=sys.argv[1]
for n,u in json.load(open(P+"/units.json")).items():
    if u["fold"]<0: continue
    a,b=f"{P}/{n}-tr-c8.zarr",f"{P}/{n}-few-c8.zarr"; os.makedirs(b,exist_ok=True); shutil.copy(a+"/.zarray",b); K={}
    for f in os.listdir(a):   # chunks of 128^3 coarse cells hold 8^3 cells of 16^3
        if f==".zarray": continue
        o=np.array([int(x) for x in f.split(".")])*8; c=np.fromfile(a+"/"+f,"u1").reshape(8,16,8,16,8,16); K[f]=(c,[tuple(o+k) for k in np.argwhere(c.any((1,3,5)))])
    cl=sorted({tuple(x//2 for x in k) for _,l in K.values() for k in l}); r=np.random.default_rng([7,*n.encode()]); cl=[cl[i] for i in r.permutation(len(cl))]; al=[k for _,l in K.values() for k in l]; keep=set(); m=0
    for q in cl:
        if m*4>=len(al): break
        keep.add(q); m+=sum(tuple(x//2 for x in k)==q for k in al)
    for f,(c,l) in K.items():
        c=c.copy()
        for k in l:
            if tuple(x//2 for x in k) not in keep: c[k[0]%8,:,k[1]%8,:,k[2]%8]=0
        if c.any(): c.tofile(b+"/"+f)
    print(n,len(al),m)
