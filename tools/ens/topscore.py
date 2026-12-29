"""topscore.py read PTS.npz MAP OUT.npy: a net's answer at a judge's points (toppts.py), as turnjudge.py takes it: the largest mean over 1.5 voxels along the normal, 4 voxels to each side; 0: not read, or 0 over a whole chunk of the map, which the file then leaves out (where another net of the line has read, pair and loo take it as the answer 0). A map of 3 GB becomes 3 MB and can go
topscore.py pair PTS.npz LO,HI FIRST=OUT.npy NAME=OUT.npy ..: agreement with the teachers' marks (ink over .5 of the stretched mean, blank to .05) by turnjudge.py's rule: area under the curve and distance d', in all and by the piece of the strip; errors by places of 4.8 mm, each net paired with the first and with the one before it
topscore.py loo PTS.npz LO,HI PREFIX NAME=OUT.npy ..: the readers' own figure on the same places: each of V3, V4 and Studio (PREFIX-v3.npy .., topreaders.py) against the mean of the other two, and the nets against the same two; the mean of the three. It says how well a reader agrees with readers, not how well any of them finds ink"""
import sys,os,re,json,numpy as np
from statistics import NormalDist; import warnings; warnings.simplefilter("ignore")
Q=np.vectorize(lambda a: 2**.5*NormalDist().inv_cdf(min(max(a,1e-4),1-1e-4)))
src=open(os.environ.get("TURNJUDGE","/root/r0211/turnjudge.py")).read(); exec(src[src.index("def along"):src.index('if sys.argv[1]=="pts"')])
Z=np.load(sys.argv[2])
if sys.argv[1]=="read":
    P,N=Z["P"].astype(float),Z["n"].astype(float); O=np.arange(-9,10)*.5; G0=(sys.argv[3],P,N,O); o=np.argsort(np.floor(P/192).astype(np.int64)@np.array([1<<40,1<<20,1]),kind="stable"); from multiprocessing import Pool
    with Pool(int(os.environ.get("JOBS","8"))) as e: R=e.map(along,np.array_split(o,256),chunksize=1)
    y=np.zeros(len(P),"f4"); s=np.zeros(len(P),bool); y[o],s[o]=(np.concatenate([r[k] for r in R]) for k in (0,1)); np.save(sys.argv[4],np.where(s,np.clip(np.rint(y),1,255),0).astype("u1")); print("read at %.4f of the points"%s.mean())
elif sys.argv[1]=="loo":
    lo,hi=map(float,sys.argv[3].split(",")); R=np.stack([np.load(sys.argv[4]+"-"+n+".npy") for n in ("v3","v4","st")]); NET=[x.split("=") for x in sys.argv[5:]]; Y=[np.load(d) for _,d in NET]; ok=np.all([y>0 for y in R],0)&np.any([y>0 for y in Y],0)&(Z["t"]>0); Y=[np.maximum(y,1) for y in Y]; blk=np.unique(Z["rc"]//64,axis=0,return_inverse=True)[1].ravel(); G=blk.max()+1; rg=np.random.default_rng(1); H=[]
    for j in range(3):
        t=((R[[k for k in range(3) if k!=j]].astype(float)-1).mean(0)/254-lo)/(hi-lo); i=(t>.5)&ok; b=(t<=.05)&ok; H.append([[np.bincount(blk[c]*256+y[c],minlength=G*256).reshape(G,256) for c in (b,i)] for y in [R[j],*Y]]); print("against the other two of","V3 V4 Studio".split()[j],": %.1f cm2, ink %.3f of it"%((i|b).sum()*(37.45e-4)**2,i.sum()/(i|b).sum()))
    H=np.array(H,"f4")
    def au(w): h=np.tensordot(w,H,(0,3)); A,K=h[:,:,1],h[:,:,0]; return (A*(np.cumsum(K,2)-K/2)).sum(2)/np.maximum(A.sum(2)*K.sum(2),1)
    v=au(np.ones(G)); E=np.array([au(np.bincount(rg.integers(0,G,G),minlength=G).astype(float)) for _ in range(400)]); D,F=Q(v).mean(0),Q(E).mean(1); m,e=v.mean(0),E.mean(1); N=["a reader"]+[n for n,_ in NET]
    for k,n in enumerate(N): print("  LOO %-10s %.3f +- %.3f, d' %.2f"%(n,m[k],e[:,k].std(),D[k])+("; less a reader %+.3f +- %.3f, d' %+.2f +- %.2f"%(m[k]-m[0],(e[:,k]-e[:,0]).std(),D[k]-D[0],(F[:,k]-F[:,0]).std()) if k else "  (V3 %.3f, V4 %.3f, Studio %.3f)"%tuple(v[:,0]))+("; less %s %+.3f +- %.3f, d' %+.2f +- %.2f"%(N[1],m[k]-m[1],(e[:,k]-e[:,1]).std(),D[k]-D[1],(F[:,k]-F[:,1]).std()) if k>1 else ""))
else:
    lo,hi=map(float,sys.argv[3].split(",")); NET=[x.split("=") for x in sys.argv[4:]]; Y=[np.load(d) for _,d in NET]; ok=np.any([y>0 for y in Y],0); Y=[np.maximum(y,1) for y in Y]; t=((Z["t"].astype(float)-1)/254-lo)/(hi-lo); i,b=t>.5,t<=.05; T,rc=Z["turn"],Z["rc"]; blk=np.unique(rc//64,axis=0,return_inverse=True)[1].ravel(); rg=np.random.default_rng(1)
    def line(name,m):
        m=m&ok&(i|b); B=np.unique(blk[m],return_inverse=True)[1]; G=B.max()+1 if len(B) else 0; I=i[m]
        if G<6 or I.sum()<200: return
        H=np.array([[np.bincount(B[I==c]*256+y[m][I==c],minlength=G*256).reshape(G,256) for c in (0,1)] for y in Y],"f4")
        def au(w): h=np.tensordot(w,H,(0,2)); A,K=h[:,1],h[:,0]; return (A*(np.cumsum(K,1)-K/2)).sum(1)/np.maximum(A.sum(1)*K.sum(1),1)
        v=au(np.ones(G)); E=np.array([au(np.bincount(rg.integers(0,G,G),minlength=G).astype(float)) for _ in range(400)]); D,F=Q(v),Q(E); p=lambda k,j: "%+.3f +- %.3f, d' %+.2f +- %.2f"%(v[k]-v[j],(E[:,k]-E[:,j]).std(),D[k]-D[j],(F[:,k]-F[:,j]).std())
        print("%s: %.1f cm2, ink %.3f of it, %d places"%(name,m.sum()*(37.45e-4)**2,I.mean(),G))
        for k,(n,_) in enumerate(NET): print("  %-10s %.3f +- %.3f, d' %.2f"%(n,v[k],E[:,k].std(),D[k])+("; less %s %s"%(NET[0][0],p(k,0)) if k else "")+("; less %s %s"%(NET[k-1][0],p(k,k-1)) if k>1 else ""))
    line("TOP all",np.ones(len(t),bool)); [line(str(Z["names"][j]) if "names" in Z.files else "TOP strip from %.1f m"%(j*20000*8*9.362e-6),T==j) for j in np.unique(T)]
