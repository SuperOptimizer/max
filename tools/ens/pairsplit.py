"""pairsplit.py NAME=REC.bin..: records of the unseen pair (first24 score, whyr.py rec) side by side, as they stand and without the 13 places that hold de Meij's letters alone (cells.npz of gapsrc.py in $GAP); each less the first and less the last, errors paired by blocks of 4.4 mm"""
import sys,os,numpy as np; sys.path.insert(0,"/root/maxg/tools/ph1"); from unseen import D,auc,at5
z=np.load(os.environ.get("GAP","/root/ph2/gap")+"/cells.npz"); dm={tuple(a) for a in z["at"][np.unique(z["n"][z["C"]==2])]}; print(len(dm),"places with de Meij's ink; other ink in them:",int(np.isin(z["n"],np.unique(z["n"][z["C"]==2]))[(z["C"]<2)].sum()),"cells; blank",int((np.isin(z["n"],np.unique(z["n"][z["C"]==2]))&((z["C"]==4)|(z["C"]==5))).sum()))
F=[a.split("=") for a in sys.argv[1:]]; b0={}
def rd(f,no):
    x=np.fromfile(f,D); x=x[x["item"]<1000]; k=np.array([tuple(a) in dm for a in x["at"]]); x=x[~k] if no else x; o=[]; r=np.random.default_rng(1)
    for i in np.unique(x["item"]):
        m=x["item"]==i; g=np.unique(x["at"][m]//512,axis=0,return_inverse=True)[1].ravel(); G=g.max()+1; W=np.stack([np.bincount(r.integers(0,G,G),minlength=G) for _ in range(2000)]); h=np.zeros((G,3,256)); np.add.at(h,g,x["h"][m]); s=h.sum(0); B=np.tensordot(W,h,1); o.append((auc(s[0],s[1]),auc(B[:,0],B[:,1]),at5(s[0],s[1]),at5(B[:,0],B[:,1])))
    return o
for no in (0,1):
    print("without de Meij's letters" if no else "the pair as it stands"); R={n:rd(f,no) for n,f in F}; a=R[F[0][0]]; c=R[F[-1][0]]
    for n,_ in F:
        v=R[n]; d=lambda w: "%+.3f+-%.3f"%(np.mean([v[i][0]-w[i][0] for i in (0,1)]),np.mean([v[i][1]-w[i][1] for i in (0,1)],0).std()); print("  %-22s 0306B %.3f  0343 %.3f  mean %.3f  ink at 5 %% %.1f   less %s %s   less %s %s"%(n,v[0][0],v[1][0],(v[0][0]+v[1][0])/2,50*(v[0][2]+v[1][2]),F[0][0],d(a),F[-1][0],d(c)))
