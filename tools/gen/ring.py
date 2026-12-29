"""ring.py ARM.. : slabnet.py's maps (--vox 1, the last val-*.vox) scored by the distance from the middle of the scored piece (128 x 128; its larger coordinate): U, the net that never saw the scroll, AUC of ink against the blank of the face, mean over the units (the fragments as one). A+B: the mean of several arms' figures"""
import sys,json,glob,numpy as np
U=json.load(open("pack/units.json")); N=[n for n in U if U[n]["fold"]>=0]; J=[len(json.load(open(f"slabs/{n}-va.json"))) for n in N]; O=np.cumsum([0]+J)
y=np.abs(np.arange(128)-63.5); d=np.maximum(y[:,None],y[None]); E=[0,24,40,52,60,64]; Rg=[(d>=a)&(d<b) for a,b in zip(E,E[1:])]
L={n:np.asarray(np.memmap(f"slabs/{n}-va.lab","u1","r",shape=(j,256,256))[:,64:192,64:192]) for n,j in zip(N,J)}
def one(a):
    P=[np.fromfile(max(glob.glob(f"sruns/{a}-f{f}/val-*.vox"),key=lambda p:int(p.split("-")[-1][:-4])),"u1").reshape(-1,128,128) for f in range(3)]; o={}
    for i,n in enumerate(N):
        p=P[U[n]["fold"]][O[i]:O[i+1]]; r=[]
        for m in Rg+[d<65]:
            q,l=p[:,m],L[n][:,m]; h=[np.bincount(q[l==k],minlength=256).astype(float) for k in (2,1)]; r.append((h[0]*(np.cumsum(h[1])-h[1]/2)).sum()/(h[0].sum()*h[1].sum()))
        o.setdefault("frag" if n.startswith("frag") else n,[]).append(r)
    return np.array([np.mean(v,0) for v in o.values()])
b=None; print("pixels from the middle:".ljust(26)+" ".join(f"{a}-{c}".rjust(14) for a,c in zip(E,E[1:]))+"            all")
for a in sys.argv[1:]:
    r=np.mean([one(x) for x in a.split("+")],0); b=r if b is None else b; e=(r-b).std(0,ddof=1)/len(r)**.5
    print(a[:25].ljust(26)+" ".join((f"{v:.4f}" if r is b else f"{w:+.4f}+-{x:.4f}").rjust(14) for v,w,x in zip(r.mean(0),(r-b).mean(0),e)))
