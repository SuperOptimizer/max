"""score.py UNITS.json RUNS BASE ARM.. [--step N]: the bench's table. RUNS/ARM-f0..2/val-STEP.bin (src/train.c --val: a record a scored crop, the counts of the net's values by truth). For a unit: U, the AUC of ink against the blank of the written face from the run whose training left the unit out; S, the mean of the
same from the two runs that trained on its other places; the gap S - U; false: the share of the face's blank over .5 in U's run. ARM.e2: the arm's second average (RUNS/ARM-fF.e2); A+B+C: the mean of the figures of several arms (seeds of one). An arm less BASE is paired by unit, with the error over the units
(sd / sqrt n: holds the places' and a part of the training's own chance) and that of a bootstrap over blocks of 512^3 inside the units (the places' alone). The four fragments count as one unit"""
import sys,json,glob,os,numpy as np
D=np.dtype([("item","<i4"),("at","<i4",3),("h","<i4",(3,256))]); A=sys.argv[1:]; step=None
if "--step" in A: i=A.index("--step"); step=A[i+1]; del A[i:i+2]
U=json.load(open(A[0])); R=A[1]; N=[n for n in U if U[n]["fold"]>=0]; B=300
def auc(p,q): p,q=p.astype(float),q.astype(float); return (p*(np.cumsum(q,-1)-q/2)).sum(-1)/np.maximum(p.sum(-1)*q.sum(-1),1)
def tpr(s,f=.05): c=np.cumsum(s[1][::-1])/s[1].sum(); return np.cumsum(s[0][::-1])[np.searchsorted(c,f)]/s[0].sum()
def run(d):
    F=glob.glob(d+"/val-*.bin")
    if not F: return None
    f=max(F,key=lambda x:int(x.split("-")[-1][:-4])) if step is None else f"{d}/val-{step}.bin"
    if not os.path.exists(f): return None
    r=np.fromfile(f,D); o={}
    for i,n in enumerate(N):
        m=r["item"]==i; g=np.unique(r["at"][m]//512,axis=0,return_inverse=True)[1].ravel(); G=g.max()+1; w=np.random.default_rng(1); W=np.stack([np.bincount(w.integers(0,G,G),minlength=G) for _ in range(B)]); h=np.zeros((G,2,256)); np.add.at(h,g,r["h"][m][:,:2]); s=h.sum(0)
        o[n]=(auc(s[0],s[1]),auc(np.tensordot(W,h[:,0],1),np.tensordot(W,h[:,1],1)),tpr(s),s[1][128:].sum()/s[1].sum(),s[0][128:].sum()/s[0].sum())
    return o
def one(a):
    b,_,e=a.partition("."); X=[run(f"{R}/{b}-f{f}"+(f".{e}" if e else "")) for f in range(3)]; u={}; q=lambda n:"frag" if n.startswith("frag") else n
    for n in N:
        f=U[n]["fold"]
        if X[f] is None: continue
        s=[X[k][n] for k in range(3) if k!=f and X[k]]; u.setdefault(q(n),[]).append(X[f][n]+(np.mean([v[0] for v in s]) if s else np.nan,np.mean([v[3] for v in s]) if s else np.nan))
    return {k:[np.mean([x[i] for x in v],0) for i in range(7)] for k,v in u.items()}
def arm(a):
    e="."+a.partition(".")[2] if "." in a and "+" in a else ""; L=[one(x if "." in x or not e else x+e) for x in a.split("+")]; L=[x for x in L if x]
    return {k:[np.mean([x[k][i] for x in L if k in x],0) for i in range(7)] for k in L[0]} if L else {}
if __name__=="__main__":
    T={a:arm(a) for a in A[2:]}; b=T[A[2]]; K=list(b)
    print(f"base {A[2]}\n{'arm':16s} units unseen U  seen S    gap  ink at 5% blank  false U/S | U less base: mean +-units +-places up/down false | by unit: "+" ".join(k.rjust(6) for k in K))
    for a,t in T.items():
        k=[x for x in K if x in t]
        if not k: print(a,"nothing yet"); continue
        d=np.array([t[x][0]-b[x][0] for x in k]); df=np.array([t[x][3]-b[x][3] for x in k]); se=lambda v:v.std(ddof=1)/len(k)**.5 if len(k)>1 else np.nan; bs=np.mean([t[x][1]-b[x][1] for x in k],0).std(); M=lambda i:np.nanmean([t[x][i] for x in k])
        print(f"{a[-16:]:16s} {len(k):3d}   {M(0):.4f}  {M(5):.4f}  {M(5)-M(0):+.3f}  {M(2)*100:4.1f}            {M(3)*100:4.1f}/{M(6)*100:4.1f}% | "+("" if a==A[2] else f"{d.mean():+.4f} +-{se(d):.4f} +-{bs:.4f} {(d>0).sum()}/{(d<0).sum()} {df.mean()*100:+.1f}+-{se(df)*100:.1f}%").ljust(50)+"| "+" ".join((f"{t[x][0]:.3f}" if a==A[2] else f"{t[x][0]-b[x][0]:+.3f}").rjust(6) if x in t else "     -" for x in K))
    print("seen S, base:        "+" ".join(f"{k} {b[k][5]:.3f}" for k in K)); print("+-places of U, base: "+" ".join(f"{k} {b[k][1].std():.3f}" for k in K))
