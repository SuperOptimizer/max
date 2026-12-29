# gain.py A B: how much more the arm B gains from the window beyond .3 (r3) and .6 mm (r6) than A, on 0306B and 0343, by paired blocks (rch-A, rch-B of first24 --reach)
import sys,numpy as np; sys.path.insert(0,"/root/max/tools/ph1"); import unseen as U
def cum(f,i,hid):
    x=np.fromfile(f,U.D); m=x["item"]==i+2000*hid; return x["at"][m],x["h"][m]
v=np.fromfile(f"rch-{sys.argv[1]}/w.bin",U.D); print("items",np.unique(v["item"]),"records",len(v))
for hid,F in ((0,("r3","r6","w")),(1,("h3","h6","hw"))):
    out={}
    its=[i for i in np.unique(np.fromfile(f"rch-{sys.argv[1]}/{F[0]}.bin",U.D)["item"])]; its=[its[0],its[-1]] if len(its)>2 else its
    for n in sys.argv[1:3]:
        for f in F:
            for i in its:
                x=np.fromfile(f"rch-{n}/{f}.bin",U.D); m=x["item"]==i; g=np.unique(x["at"][m]//512,axis=0,return_inverse=True)[1].ravel(); G=g.max()+1
                W=np.stack([np.bincount(np.random.default_rng(k).integers(0,G,G),minlength=G) for k in range(2000)]); h=np.zeros((G,3,256)); np.add.at(h,g,x["h"][m]); s=h.sum(0); B=np.tensordot(W,h,1); out[n,f,i]=(U.auc(s[0],s[1]),U.auc(B[:,0],B[:,1]))
    for near in F[:2]:
        for n in sys.argv[1:3]:
            d=[np.mean([out[n,F[2],i][k]-out[n,near,i][k] for i in its],0) for k in (0,1)]; print("hidden" if hid else "open",n,"whole less",near,f"{d[0]:+.3f}+-{np.std(d[1]):.3f}")
        a,b=sys.argv[1:3]; d=[np.mean([out[b,F[2],i][k]-out[b,near,i][k]-out[a,F[2],i][k]+out[a,near,i][k] for i in its],0) for k in (0,1)]; print("   ",b,"less",a,f"{d[0]:+.3f}+-{np.std(d[1]):.3f}")
        d=[np.mean([out[b,F[2],i][k]-out[a,F[2],i][k] for i in its],0) for k in (0,1)]
    print("whole window",b,"less",a,f"{d[0]:+.3f}+-{np.std(d[1]):.3f}")
