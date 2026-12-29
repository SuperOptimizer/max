"""nearfar.py DIR: gap8.sh's four readings: by volume, the score against the teachers' maps on crops trained on once and on crops far from all trained ones, by the long run's save and by step 9,000, which had neither; the difference of the differences is what training on a place gives there and nowhere else. Errors: crops drawn again within a volume, the same draw for both saves"""
import sys,numpy as np; sys.path.insert(0,"/root/maxg/tools/ph1"); from unseen import D,auc
d=sys.argv[1]; R={}; r=np.random.default_rng(1); B=600
for w in ("near","far"):
    K={tuple(int(v)+32 for v in l.split()[:3]):l.split()[7].split("/")[-1][4:-5] for l in open(f"{d}/u-{w}.lst")}
    X=[np.fromfile(f"{d}/fbs/u-{w}-{s}.bin",D) for s in ("144","9")]; X=[x[x["item"]//1000==0] for x in X]; assert (X[0]["at"]==X[1]["at"]).all(); k=np.array([K[tuple(int(v) for v in a)] for a in X[0]["at"]])
    for s in sorted(set(k)):
        h=[x["h"][k==s].astype(np.int64) for x in X]; i=r.integers(0,len(h[0]),(B,len(h[0]))); R.setdefault(s,{})[w]=[(auc(*q.sum(0)[:2]),(lambda b: auc(b[:,0],b[:,1]))(q[i].sum(1)),len(q)) for q in h]
print("%-26s %-22s %-22s"%("papyrus, scan","trained once: 9,000 long","far: 9,000 long"))
S=[s for s in R if len(R[s])==2]
for s in S: a,b=R[s]["near"],R[s]["far"]; print("%-26s %.3f %.3f (%2d)   %.3f %.3f (%2d)   gain near %+.3f, far %+.3f+-%.3f"%(s,a[1][0],a[0][0],a[0][2],b[1][0],b[0][0],b[0][2],a[0][0]-a[1][0],b[0][0]-b[1][0],(b[0][1]-b[1][1]).std()))
m=lambda w,n: (np.mean([R[s][w][n][0] for s in S]),np.mean([R[s][w][n][1] for s in S],0))
for w in ("near","far"): a,b=m(w,1),m(w,0); print("%-5s step 9,000 %.3f+-%.3f, long run %.3f+-%.3f, gain %+.3f+-%.3f"%(w,a[0],a[1].std(),b[0],b[1].std(),b[0]-a[0],(b[1]-a[1]).std()))
g=[m(w,0)[i]-m(w,1)[i] for w in ("near","far") for i in (0,1)]; print("gain near less gain far %+.3f+-%.3f"%(g[0]-g[2],np.sqrt(g[1].var()+g[3].var())))
