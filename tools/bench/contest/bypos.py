# wrong steps by distance along the strip, and by grade: bypos.py FIBSTEP_DIR LAYDIR ..
import sys, os, numpy as np, re
F=sys.argv[1]; src=open(F).read().split('if __name__')[0]
for D in sys.argv[2:]:
    sys.argv=["f",D+"/s",D+"/sl.npz"]; os.chdir(D)
    g={"__file__":F,"__name__":"f"}
    try: exec(src,g)
    except Exception as e: print("head:",type(e).__name__,e); raise
    R=np.load("s-steps0.npz")["R"].astype("f8"); share=g["share"]
    n2=np.concatenate([R[:,7]-R[:,9],R[:,8]-R[:,10]]); n2=n2[np.isfinite(n2)]; g["TAU"]=np.r_[n2,-n2]
    print(D, R.shape, "cols", np.nanmin(R,0).round(1), np.nanmax(R,0).round(1))
    x=R[:,2]; 
    for lab,m in (("all",np.ones(len(R),bool)),("likely",R[:,3]==2),("trusted",R[:,3]==3)):
        q=np.quantile(x[m],np.linspace(0,1,7)) if m.sum()>400 else []
        out=[]
        for a,b in zip(q[:-1],q[1:]):
            k=m&(x>=a)&(x<=b)
            if k.sum()>200: r=share(R[k],20); out.append(f"{a:.0f}-{b:.0f}: {r[0]:.2f}+-{r[1]:.2f}")
        print(lab, m.sum(), "; ".join(out))
