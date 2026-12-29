"""own.py: a few cells of the scroll that is asked about. own(n, c, q): which of the slabs at cells c (UNIT-tr.json) are the unit's own q cells: whole clusters of 2^3 cells, drawn by chance among those that end in the lowest third (by height) of its labelled cells; the 5 are part of the 25, those of the 100.
own.py score Q BASE ARM.. [--seeds] : the units' scored slabs at least 10 mm (straight line, cell to cell) from every one of the unit's own Q cells: U of each arm, and by that distance; the fragments are left out. A+B: mean of the figures of several arms
own.py labels Q : the teachers' labels on the own cells against the hand-looked-at ones"""
import sys,json,numpy as np
U=json.load(open("/root/pack/units.json")); N=[n for n in U if U[n]["fold"]>=0]; Z=[n for n in N if not n.startswith("frag")]
def cells(n,k): return np.array(json.load(open(f"/root/slabs/{n}-{k}.json")))
def own(n,c,q):
    u=np.unique(c,axis=0); lim=np.sort(u[:,0])[len(u)//3]; cl=np.unique(c//2,axis=0,return_inverse=True)[1].ravel(); od=np.random.default_rng([5,*n.encode()]).permutation(cl.max()+1); m=np.zeros(len(c),bool); s=0
    for k in od:
        z=cl==k
        if c[z][:,0].max()>lim: continue
        if s>=q: break
        m|=z; s+=len(np.unique(c[z],axis=0))
    return m
def far(n,q):   # each scored slab's distance, mm, to the nearest of the own q cells
    c=cells(n,"tr"); o=np.unique(c[own(n,c,q)],axis=0); return np.sqrt((((cells(n,"va")[:,None]-o[None])*128*U[n]["um"]/1000)**2).sum(-1)).min(1)
CUT=dict(v3=.70,v4=.57,studio=.85)
def votes(M):   # maps u8 by net -> 0 unknown, 1 blank, 2 ink: ink where two agree, blank where all are low
    ink=sum((M[k]>CUT[k]*255).astype(int) for k in M); R=(M["v3"].astype(int)+M["v4"])/2; bl=(R<.28*255)&(M["studio"]<.21*255) if "studio" in M else R<.28*255; ok=np.all([M[k]>0 for k in M],0); return np.where(~ok,0,np.where(ink>=2,2,np.where(bl,1,0))).astype("u1")
if __name__=="__main__" and sys.argv[1]=="score":
    import glob; V=sys.argv; sys.argv=["x","/root/pack/units.json","/root/sruns"]; import score as S; sys.argv=V
    q=int(sys.argv[2]); A=sys.argv[3:]; B=[(10,1e9),(10,20),(20,40),(40,1e9)]; D={n:far(n,q) for n in Z}
    def one(a):
        o={}
        for f in range(3):
            g=glob.glob(f"/root/sruns/{a}-f{f}/val-*.bin")
            if not g: continue
            r=np.fromfile(max(g,key=lambda x:int(x.split("-")[-1][:-4])),S.D)
            for n in Z:
                if U[n]["fold"]!=f: continue
                h=r["h"][r["item"]==N.index(n)]; assert len(h)==len(D[n]); o[n]=[]
                for a0,b0 in B: w=h[(D[n]>=a0)&(D[n]<b0)][:,:2].sum(0).astype(float); o[n]+=[S.auc(w[0],w[1]) if w[0].sum()>2000 and w[1].sum()>2000 else np.nan]
                w=h[D[n]>=10][:,1].sum(0); o[n]+=[w[128:].sum()/w.sum()]
        return o
    def arm(a): L=[one(x) for x in a.split("+")]; return {n:np.mean([x[n] for x in L if n in x],0) for n in Z if any(n in x for x in L)}
    b=arm(A[0]); se=lambda d:f"{np.nanmean(d):+.4f}+-{np.nanstd(d,ddof=1)/max(np.isfinite(d).sum(),1)**.5:.4f}"
    print(f"at least 10 mm from the {q} own cells; {'arm':14s} U      less {A[0][:20]} up/down blank>.5 | at 10-20, 20-40, 40+ mm | "+" ".join(n.rjust(6) for n in Z)); print(" "*40+"scored slabs: "+" ".join(f"{n} {int((D[n]>=10).sum())}" for n in Z))
    for a in A:
        t=arm(a); k=[n for n in Z if n in t and n in b]; d=np.array([t[n]-b[n] for n in k]); print(f"{a[:28]:28s} {len(k):2d} {np.mean([t[n][0] for n in k]):.4f} {se(d[:,0])} {(d[:,0]>0).sum()}/{(d[:,0]<0).sum()} {se(d[:,4]*100)} | "+" ".join(se(d[:,i]) for i in (1,2,3))+" | "+" ".join((f"{t[n][0]:.3f}" if a==A[0] else f"{t[n][0]-b[n][0]:+.3f}") if n in t else "     -" for n in Z))
if __name__=="__main__" and sys.argv[1]=="labels":
    q=int(sys.argv[2]); print("unit    slabs | known by hand: ink, blank Mpx | teachers: ink and blank of it known, % | their ink right, % | their blank right, % | ink found, % of the hand's")
    for n in Z:
        c=cells(n,"tr"); i=np.nonzero(own(n,c,q))[0]; h=np.memmap(f"/root/slabs/{n}-tr.lab","u1","r",shape=(len(c),256,256))[i]; t=np.memmap(f"/root/slabs/{n}-tr.tlab","u1","r",shape=(len(c),256,256))[i]; k=h>0; I=t==2; Bk=t==1; s=lambda a,b:100*a.sum()/max(b.sum(),1)
        print(f"{n:7s} {len(i):3d} | {(h==2).sum()/1e6:.2f} {(h==1).sum()/1e6:.2f} | {s(I&k,k):4.0f} {s(Bk&k,k):4.0f} | {s(I&(h==2),I&k):4.0f} | {s(Bk&(h==1),Bk&k):4.0f} | {s(I&(h==2),h==2):4.0f}   (ink among the known by hand {s(h==2,k):.0f}%)")
