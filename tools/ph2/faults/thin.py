"""thin.py: if our nets' ink were thinned to its strongest layer along the sheet's normal, how much false ink would go? (deep/, pts/; windows by lot; layers of 9.36 um, 3-layer means, -7..7)
A column is a point of the sheet with the 15 layers beside it. Ink from .5. Thinned: only local maxima along the column stay (a layer above both neighbours), once with all of them, once with the strongest alone"""
import glob,os,numpy as np
for n in ("n24","n96"):
    T=np.zeros((2,8))
    for f in sorted(glob.glob("deep/*.npz")):
        k=os.path.basename(f); d=np.load(f)
        if n not in d.files or k.rsplit(".",2)[1][0]!="R": continue
        z=np.load("pts/"+k); L=d[n].astype(np.float32); L=np.where(L>0,1/(1+np.exp(-(L-128)/16)),0); M=np.concatenate([L[:1],(L[:-2]+L[1:-1]+L[2:])/3,L[-1:]]); a=z["mm"].astype(float)**2; tb=(z['v3']<.28)&(z['v4']<.28)&(z['st']<.21); ti=(z['v3']>.70)&(z['v4']>.57)&(z['st']>.85)
        ink=M>=.5; P=np.pad(M,((1,1),(0,0)),constant_values=-1); pk=ink&(P[1:-1]>=P[:-2])&(P[1:-1]>P[2:]); st=M.argmax(0); on=slice(4,11); any_=ink.any(0); off=np.r_[0:4,11:15]
        for i,m in enumerate((tb,ti)):
            s=lambda q:float(a[m&q].sum()); T[i]+=[s(True|any_),s(any_),s(ink[on].any(0)),s(ink[off].any(0)),s(pk[on].any(0)),s(pk[off].any(0)),s(any_&(st>=4)&(st<=10)),s(any_&((st<4)|(st>10)))]
    print(n)
    for i,g in enumerate(("teachers blank","teachers ink")): t=T[i]; print("  %s, %.0f mm2; columns with ink: any layer %.4f; within 3 layers %.4f, off by 4 to 7 %.4f | after thinning, all maxima: within 3 %.4f, off %.4f | strongest alone: within 3 %.4f, off %.4f"%(g,t[0],*(t[1:]/t[0])))
