# two.py: the two columns of an arm with several seeds. two.py 'BASE1+BASE2' 'ARM1+ARM2' [a|b parts..]: changes of the seeds' means, paired errors over places; and what the seeds alone scatter
import os; import sys,io,contextlib,numpy as np
B,A=[a.split("+") for a in sys.argv[1:3]]; R=os.path.expanduser("~/ink/better/res/"); S=os.path.expanduser("~/max-wt/inkbetter/tools/ens/better/armscore.py"); src=open(S).read(); K={}
def pts(f,kind):
    g={"__name__":"x"}; sys.argv=["x",kind,"+".join(B)]+[f"{n}={R}{n}/pts-{f}.npz:nowF" for n in B+A]
    with contextlib.redirect_stdout(io.StringIO()): exec(src,g)
    return {n:g["X"][n][0] for n in B+A}
D=np.dtype([("item","<i4"),("at","<i4",3),("h","<i4",(3,256))]); auc=lambda p,q:(p*(np.cumsum(q,-1)-q/2)).sum(-1)/np.maximum(p.sum(-1)*q.sum(-1),1)
def hand(names=("0306B","0343"),suf=""):
    import os; Z={}
    for n in B+A:
        f=next(R+d+"/"+n+suf+".bin" for d in ("judge1","judge2","judge3","judge4") if os.path.exists(R+d+"/"+n+suf+".bin")); Z[n]=np.sort(np.fromfile(f,D),order=["item","at"])
    z0=Z[B[0]]; o={}
    for i,name in zip(np.unique(z0["item"]),names):
        m=z0["item"]==i; g=np.unique(z0["at"][m]//512,axis=0,return_inverse=True)[1].ravel(); G=g.max()+1; r=np.random.default_rng(1); W=np.concatenate([np.ones((1,G)),[np.bincount(r.integers(0,G,G),minlength=G) for _ in range(300)]]); o[name]={}
        for n,z in Z.items(): h=np.zeros((G,3,256)); np.add.at(h,g,z["h"][m]); b=np.tensordot(W,h[:,:2],1); o[name][n]=auc(b[:,0],b[:,1])
    return o
V={"0211 columns":pts("cols","0211"),"1447 letters":pts("ann","1447"),"1447 nine":pts("nine","1447"),**hand()}; d={k:np.mean([v[n] for n in A],0)-np.mean([v[n] for n in B],0) for k,v in V.items()}
def say(k,x,v=None):
    s=""
    if v is not None and len(A)>1 and len(B)>1: s="; seeds alone +- %.4f"%np.sqrt(np.var([v[n][0] for n in A],ddof=1)/len(A)+np.var([v[n][0] for n in B],ddof=1)/len(B))
    print("%-28s %+.4f +- %.4f%s"%(k,x[0],x[1:].std(),s))
for k in d: say(k,d[k],V[k])
d["1447"]=(d["1447 letters"]+d["1447 nine"])/2; say("1447, both judges",d["1447"]); say("hand pair",(d["0306B"]+d["0343"])/2); say("(a) with 1447 never taught",(d["0306B"]+d["0343"]+d["1447"])/3); say("(b) with 1447 taught",(d["0211 columns"]+d["1447"])/2)
