"""handplace.py PIECES.tsv FAR.lst OUT.tsv [N 300] [JOBS 10]: do hand labels lie where the teachers read ink? For every set of hand labels and every scan it stands on beside a volume of the teachers' mean: the order of ink above blank in the teachers' map, cell by cell (9.6 um), over the crops that both reach (N by lot),
as the labels lie and with them moved by 1, 2 and 4 cells along each axis of the scan. A set in its place is highest unmoved and falls when it is moved; one out of place is higher somewhere else, or nowhere over .5. Where the teachers say blank by place (off a face) counts as their lowest answer.
Processor only; it reads labels and maps, no scan. FAR: the held-out pieces, told apart by their place"""
import sys,os,re,collections,numpy as np
from concurrent.futures import ProcessPoolExecutor
sys.path[:0]=["/root/ph2",os.path.dirname(os.path.abspath(__file__))+"/../ph2"]
from handens import look
G=[(0,0,0)]+[tuple(s*d if i==a else 0 for i in range(3)) for a in range(3) for d in (1,2,4) for s in (1,-1)]; n=128; M=4
def cells(t):
    d,um=int(t[3]),float(t[6]); s=d-64; e=2.4/um; e=1. if abs(e-1)<2e-3 else e; c=.5*(s-1)+.5+e*(4*np.arange(n)+2-256); return np.stack(np.meshgrid(c,c,c,indexing="ij"),-1)+np.array(t[:3],int)+32
def one(j):
    l,V=j; t=l.split(); q=cells(t); h=look(t[7],q,np.array(t[8:20],float).reshape(3,4)).reshape(n,n,n); i=h>127; b=(h==1)|((h>2)&(h<14)); T=np.zeros((n,)*3,np.uint8)
    if i.sum()+b.sum()<500: return None
    for v,A in V: x=look(v,q,np.array(A).reshape(3,4)).reshape(n,n,n); T=np.where(T==0,x,T)
    T=np.where(T==2,1,T); o=np.zeros((len(G),2,257))   # 0: the teachers know nothing there
    c=np.s_[M:-M,M:-M,M:-M]
    for k,g in enumerate(G):
        x=T[tuple(slice(M+a,n-M+a) for a in g)]
        for m,w in enumerate((i[c],b[c])): o[k,m,:256]=np.bincount(x[w],minlength=256); o[k,m,256]=w.sum()
    return o
def auc(o): a,b=o[0,1:256],o[1,1:256]; return (a*(np.cumsum(b)-b/2)).sum()/max(a.sum()*b.sum(),1)
if __name__=="__main__":
    P=[l.rstrip("\n").split("\t") for l in open(sys.argv[1])]; F={" ".join(l.split()[:8]) for l in open(sys.argv[2])}; N=int((sys.argv+["300"])[4]) if len(sys.argv)>4 else 300; J=int(sys.argv[5]) if len(sys.argv)>5 else 10; r=np.random.default_rng(1)
    E=collections.defaultdict(lambda: collections.defaultdict(list)); W=collections.defaultdict(list)
    for p in P:
        t=p[4].split()
        if len(t)<20: continue
        (E[t[4]][t[7]] if p[0]=="mean" else W[(p[1],t[4])]).append(t)
    out=open(sys.argv[3],"w"); print("set\tscan\tcrops\tink known to both\tof the ink\torder\tlow\thigh\tbest moved\tby\tmean moved 1\t2\t4\tthe teachers' mean on ink\ton blank\tink over .5\tblank over .5",file=out)
    with ProcessPoolExecutor(J) as Q:
        for (s,ct),L in sorted(W.items()):
            if ct not in E: print(s,ct.split("/")[-2][:22],"no teacher here",flush=True); continue
            C={v:np.array([[int(a) for a in t[:3]] for t in X]) for v,X in E[ct].items()}; K=[]
            for t in L:
                c=np.array(t[:3],int); R=int(t[3]); V=[]
                for v,X in C.items():
                    d=np.abs(X-c).max(1); i=int(d.argmin())
                    if d[i]<R: V.append((v,[float(a) for a in E[ct][v][i][8:20]]))
                if V: K.append((" ".join(t),V))
            K=[K[i] for i in r.permutation(len(K))[:N]]; O=[o for o in Q.map(one,K,chunksize=4) if o is not None and o[0,0,1:256].sum()+o[0,1,1:256].sum()>300]
            if not O or sum(o[0,0,1:256].sum() for o in O)<300: print(s,ct.split("/")[-2][:22],len(K),"crops near a teacher's sheet, too little known to both",flush=True); continue
            O=np.array(O); S=O.sum(0); a=[auc(x) for x in S]; e=[auc(O[r.integers(0,len(O),len(O)),0].sum(0)) for _ in range(300)]; m=int(np.argmax(a)); z=[np.mean([a[k] for k,g in enumerate(G) if max(map(abs,g))==d]) for d in (1,2,4)]
            f=[s[:-5],ct.split("/")[-2][:22],len(O),int(S[0,0,1:256].sum()),"%.2f"%(S[0,0,1:256].sum()/S[0,0,256]),"%.3f"%a[0],"%.3f"%np.percentile(e,2.5),"%.3f"%np.percentile(e,97.5),"%.3f"%a[m],"/".join(map(str,G[m])),*["%.3f"%v for v in z],*["%.2f"%((h*(np.arange(1,257)-1)).sum()/254/h.sum()) for h in S[0,:,1:256].copy()[:,:] for h in [np.r_[h,0]]],*["%.2f"%(h[127:].sum()/h.sum()) for h in S[0,:,1:256]]]; print(*f,sep="\t",file=out,flush=True); print(*f,flush=True)
