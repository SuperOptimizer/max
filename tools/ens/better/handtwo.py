"""handtwo.py BASE[+BASE2] NAME=FILE.bin ..: arms on the hand labels of two papyri outside every arm's list (PHerc0306B and 0343; first24 score's records, hand.sh): AUC of ink against blank papyrus, each less the mean of the BASE arms, paired errors over places of 512 voxels drawn anew (handjudge.py's), ink and blank over .5; then the plain mean of the two papyri"""
import sys,os,numpy as np
D=np.dtype([("item","<i4"),("at","<i4",3),("h","<i4",(3,256))]); base=sys.argv[1].split("+"); Z={a.split("=",1)[0]:np.sort(np.fromfile(a.split("=",1)[1],D),order=["item","at"]) for a in sys.argv[2:]}; z0=next(iter(Z.values())); M={}
def auc(p,q): return (p*(np.cumsum(q,-1)-q/2)).sum(-1)/np.maximum(p.sum(-1)*q.sum(-1),1)
for i,name in zip(np.unique(z0["item"]),os.environ.get("NAMES","0306B,0343").split(",")):
    m=z0["item"]==i; g=np.unique(z0["at"][m]//512,axis=0,return_inverse=True)[1].ravel(); G=g.max()+1; r=np.random.default_rng(1); W=np.concatenate([np.ones((1,G)),[np.bincount(r.integers(0,G,G),minlength=G) for _ in range(2000)]]); X={}
    for n,z in Z.items():
        assert (z["at"]==z0["at"]).all(); h=np.zeros((G,3,256)); np.add.at(h,g,z["h"][m]); b=np.tensordot(W,h[:,:2],1); s=h.sum(0); X[n]=auc(b[:,0],b[:,1]); X[n+" "]=[s[k,128:].sum()/s[k].sum() for k in (0,1)]
    B=np.mean([X[n] for n in base],0); M[name]={n:(X[n],X[n]-B) for n in Z}; print("PHerc%s, %d places"%(name,G)); [print("  %-12s %.3f %s  over .5: ink %.3f, blank %.3f"%(n,X[n][0],"" if n in base and len(base)==1 else "(%+.3f +- %.3f)"%((X[n]-B)[0],(X[n]-B)[1:].std()),*X[n+" "])) for n in Z]
print("both"); [print("  %-12s %.3f (%+.3f +- %.3f)"%(n,np.mean([M[k][n][0][0] for k in M]),np.mean([M[k][n][1][0] for k in M]),np.sqrt(sum(M[k][n][1][1:].var() for k in M))/len(M))) for n in Z]
