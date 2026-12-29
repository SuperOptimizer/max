"""handdeep.py NAME ..: see handdeep.sh"""
import sys,numpy as np
from scipy.stats import rankdata
rg=np.random.default_rng(3); D=np.arange(-4,5); W=[(c,h) for h in (0,1,2) for c in range(-4+h,5-h)]+[(0,4)]
auc=lambda v,t: (rankdata(v)[t].sum()-t.sum()*(t.sum()+1)/2)/max(t.sum()*(~t).sum(),1); at5=lambda v,t: (v[t]>np.quantile(v[~t],.95)).mean()
print("HANDDEEP hand labels of 0306B and 0343; AUC and ink found at 5 % of blank, as judged (largest within 4 voxels) and at the net's own best window, chosen on half the places")
for n in sys.argv[1:]:
    R=[]; B=[]; X=[]
    for s in ("chen306","chen343"):
        z=np.load(f"/root/arm/deep/{n}-{s}.npz"); d,t=z["deep"].astype("f4"),z["ink"]; b=np.unique(z["block"],return_inverse=True)[1]; o=np.argsort(np.bincount(b))[::-1]; half=np.zeros(len(o),bool); half[o[::2]]=True; H=half[b]; f=lambda w,m: d[np.abs(D-w[0])<=w[1]][:,m].max(0)
        for m,e in ((H,~H),(~H,H)):
            if min(t[m].sum(),(~t[m]).sum(),t[e].sum(),(~t[e]).sum())<200: continue
            w=max(W,key=lambda w: auc(f(w,m),t[m])); B.append("%s %+d (+-%d)"%(s[4:],*w)); R.append((auc(f((0,4),e),t[e]),at5(f((0,4),e),t[e]),auc(f(w,e),t[e]),at5(f(w,e),t[e]),len(t[e])))
        X.append((s[4:],[100*(d[j][t]>127).mean() for j in range(9)],[100*(d[j][~t]>127).mean() for j in range(9)]))
    R=np.array(R); q=R[:,4]/R[:,4].sum(); print("HANDDEEP %-6s as judged %.3f, %.3f; at its own depth %.3f, %.3f; windows: %s"%(n,*(q@R[:,:4]),", ".join(B)))
    for s,i,b in X: print("   %s, share over .5 at -4 .. 4: ink "%s+" ".join("%4.1f"%v for v in i)+" ; blank "+" ".join("%4.1f"%v for v in b))
