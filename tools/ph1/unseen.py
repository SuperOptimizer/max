"""unseen.py [--of NAME,NAME..] [--h] BASE.bin X.bin..: first24's records of scored places (val-STEP.bin; tools/ph2/windows.py's grid, each labelled cell once) side by side: each net's score (ink above blank papyrus), what it calls ink
over .5 on ink, blank papyrus and other blank, by scroll and the mean of the scrolls, and the ink found at the cut that calls 5 % of the blank papyrus ink (line AT5, with that cut); each less BASE, with errors paired by blocks of 4.4 mm (2,000 draws). --of: the scrolls' names in the records' order; --h: the hidden cells (first24 --hide)
unseen.py --list BLOCKS SCAN T: the chunks of T^3 of the scan whose path holds SCAN that the cores of BLOCKS touch, for infer --list
unseen.py --map MAPS BLOCKS OUT.bin [SCANS]: the same record from maps another net made (MAPS/SCAN.zarr, infer's, on the scan's voxels): the cells and labels first24 takes"""
import sys,numpy as np
D=np.dtype([("item","<i4"),("at","<i4",3),("h","<i4",(3,256))])
def auc(p,q): p,q=p.astype(float),q.astype(float); return (p*(np.cumsum(q,-1)-q/2)).sum(-1)/np.maximum(p.sum(-1)*q.sum(-1),1)
def at5(p,q,f=.05):   # the share of ink found where a cut calls 5 % of the blank papyrus ink: it does not hang on where a net's answers lie
    p,q=[np.concatenate([np.zeros(v.shape[:-1]+(1,)),np.cumsum(v[...,::-1].astype(float),-1)],-1)/np.maximum(v.sum(-1,keepdims=True),1) for v in (p,q)]
    k=np.clip((q<=f).sum(-1,keepdims=True)-1,0,255); g=lambda v,i: np.take_along_axis(v,i,-1)[...,0]; a,b,c,d=g(q,k),g(q,k+1),g(p,k),g(p,k+1); return c+(d-c)*np.clip((f-a)/np.maximum(b-a,1e-12),0,1)
def cut5(q,f=.05):   # the answer (0 to 1) above which 5 % of the blank papyrus lies
    v=np.cumsum(q[::-1].astype(float))/max(q.sum(),1); return 1-(np.searchsorted(v,f)+1)/256
def main(a):
    names=None; hid=0
    while a[0].startswith("--"):
        if a[0]=="--of": names=a[1].split(","); a=a[2:]
        else: hid=1; a=a[1:]
    R={}
    for f in a:
        x=np.fromfile(f,D); x=x[x["item"]//1000==(2 if hid else 0)]; r=np.random.default_rng(1); R[f]=[]
        for i in np.unique(x["item"]):
            m=x["item"]==i; g=np.unique(x["at"][m]//512,axis=0,return_inverse=True)[1].ravel(); G=g.max()+1; W=np.stack([np.bincount(r.integers(0,G,G),minlength=G) for _ in range(2000)]); h=np.zeros((G,3,256)); np.add.at(h,g,x["h"][m]); s=h.sum(0); B=np.tensordot(W,h,1)
            ov=lambda q: q[...,128:].sum(-1)/np.maximum(q.sum(-1),1)
            R[f].append((auc(s[0],s[1]),auc(B[:,0],B[:,1]),ov(s),ov(B),int((h[:,0].sum(1)>0).sum()),G,at5(s[0],s[1]),at5(B[:,0],B[:,1]),cut5(s[1])))
    b=R[a[0]]; n=len(b); names=names or [str(i) for i in range(n)]
    for f,v in R.items():
        assert len(v)==n,"other scrolls in "+f
        for i in range(n): print(f"{f[-34:]:34s} {names[i]:7s} {v[i][0]:.3f}+-{v[i][1].std():.3f}  less first {v[i][0]-b[i][0]:+.3f}+-{(v[i][1]-b[i][1]).std():.3f}  ink {100*v[i][2][0]:5.1f} %  blank {100*v[i][2][1]:5.2f} % ({100*(v[i][2][1]-b[i][2][1]):+.2f}+-{100*(v[i][3][:,1]-b[i][3][:,1]).std():.2f})  other blank {100*v[i][2][2]:5.2f} %  ({v[i][4]} of {v[i][5]} blocks hold ink)")
        t=np.mean([x[7]-y[7] for x,y in zip(v,b)],0); print(f"{f[-34:]:34s} AT5     ink found at 5 % of the blank: "+", ".join(f"{names[i]} {100*v[i][6]:.1f}+-{100*v[i][7].std():.1f} (cut {v[i][8]:.2f})" for i in range(n))+f"; mean {100*np.mean([x[6] for x in v]):.1f} %, less first {100*np.mean([x[6]-y[6] for x,y in zip(v,b)]):+.1f}+-{100*t.std():.1f}")
        d=np.mean([x[1]-y[1] for x,y in zip(v,b)],0); e=np.mean([x[3][:,1]-y[3][:,1] for x,y in zip(v,b)],0)
        print(f"{f[-34:]:34s} MEAN    {np.mean([x[0] for x in v]):.3f}         less first {np.mean([x[0]-y[0] for x,y in zip(v,b)]):+.3f}+-{d.std():.3f}  blank {100*np.mean([x[2][1] for x in v]):.2f} % ({100*np.mean([x[2][1]-y[2][1] for x,y in zip(v,b)]):+.2f}+-{100*e.std():.2f})")
def place(l,rim,N9=256):
    """a line of BLOCKS: its scan, its labels, the crop's place, the voxels of the core's cells of 9.6 um along an axis (from the crop's place), their exact places, the matrix"""
    t=l.split(); d=int(t[3]); um=float(t[6]); s=d-64; e=2.4/um; e=1. if abs(e-1)<2e-3 else e; c=.5*(s-1)+.5+e*(4*np.arange(rim,N9-rim)+2-512)
    return t[4],t[7],np.array(t[:3],int)+32,np.clip(np.floor(c+.5),0,s-2).astype(int),c,np.array(t[8:20],float).reshape(3,4)
def frommap(maps,blocks,out,scans=None,rim=32):
    import os,json; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))+"/.."); from zr import read
    G=[]; R=[]
    for l in open(blocks):
        ct,lab,at,p,c,A=place(l,rim); n=ct.rstrip("/").removesuffix("/0").split("/")[-1]; ct=f"{scans}/{n}/0" if scans else ct
        if lab not in G: G.append(lab)
        T=json.load(open(f"{maps}/{n}/.zarray"))["chunks"][0]
        for k in np.ndindex(*((at+p[-1])//T-(at+p[0])//T+1)):
            k=(at+p[0])//T+k
            if not os.path.exists(f"{maps}/{n}/%d/%d/%d"%tuple(k)): raise SystemExit(f"unseen: {maps}/{n} has no chunk %d/%d/%d: infer has not finished"%tuple(k))   # (infer writes empty ones too)
        w=int(p[-1]-p[0]+1); box=lambda z: read(z,*(at+p[0]),w,w,w)[np.ix_(p-p[0],p-p[0],p-p[0])]
        v=box(f"{maps}/{n}"); x=box(ct); g=np.stack(np.meshgrid(c,c,c,indexing="ij"),-1)+at; q=np.floor(g@A[:,:3].T+A[:,3]+.5).astype(int).reshape(-1,3); lo=q.min(0); hi=q.max(0)+1
        sh=json.load(open(lab+"/.zarray"))["shape"]; a=np.maximum(lo,0); b=np.minimum(hi,sh); L=np.zeros(hi-lo,np.uint8); L[tuple(slice(i,j) for i,j in zip(a-lo,b-lo))]=read(lab,*a,*(b-a)); L=np.where(x>0,L[tuple((q-lo).T)].reshape(v.shape),0)
        r=np.zeros((),D); r["item"]=G.index(lab); r["at"]=at
        for k,w in enumerate((L>127,(L==1)|((L>2)&(L<14)),L==2)): r["h"][k]=np.bincount(v[w],minlength=256)
        R.append(r)
    np.array(R,D).tofile(out); print(out,len(R),"places of",[g.split("/")[-1] for g in G])
def chunks(blocks,scan,T,rim=32):
    S=set()
    for l in open(blocks):
        ct,_,at,p,_,_=place(l,rim)
        if scan in ct: a=(at+p[0])//T; b=(at+p[-1])//T; S|={tuple(int(x) for x in a+k) for k in np.ndindex(*(b-a+1))}
    for k in sorted(S): print(*k)
if __name__=="__main__":
    if sys.argv[1]=="--map": frommap(*sys.argv[2:])
    elif sys.argv[1]=="--list": chunks(*sys.argv[2:4],int(sys.argv[4]))
    else: main(sys.argv[1:])
