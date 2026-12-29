"""labarm.py OUT N SEED BASE.lst WA WB [SHARE .5] [NOT p(herc)?1667]: two lists of N crops that differ only in whose labels one papyrus has. WA/pieces.tsv (join.sh cut) gives the crops; OUT-a.lst reads WA/s, OUT-b.lst the same boxes of WB/s (another net's labels on the same surface and grid).
SHARE of the crops from there, the rest by lot out of BASE.lst without that papyrus (NOT: a pattern, case ignored): the same lines at the same places of both lists. A crop counts only if B knows .8 of the cells that A knows, and A .8 of B's (COUNTS of cover.py: WA/counts, WB/counts). Drawn by labelled face alone, whatever ink either holds, each once. WA, WB: full paths"""
import os,re,sys,numpy as np
BL=16; C={}
def count(W,v):   # the volume by blocks of 16 voxels: known, ink
    if (W,v) not in C:
        f=f"{W}/counts/{re.sub('[^A-Za-z0-9.-]','_',(W+'/s/'+v).strip('/'))}.npz"; C[W,v]=None
        if os.path.exists(f): z=np.load(f); p=z["p"]; K=np.zeros((2,*(p.max(0)+1)),"f4"); K[(0,*p.T)]=z["k"]; K[(1,*p.T)]=z["i"]; C[W,v]=K
    return C[W,v]
def cells(W,v,o,d):
    K=count(W,v)
    if K is None: return 0.,0.
    s=tuple(slice(max(0,round(a/BL)),max(0,round((a+d)/BL))) for a in o); return tuple(float(k[s].sum()) for k in K)
if __name__=="__main__":
    out,N,seed,base,WA,WB=sys.argv[1:7]; N=int(N); SH=float(sys.argv[7]) if len(sys.argv)>7 else .5; NOT=sys.argv[8] if len(sys.argv)>8 else "p(herc)?1667"; r=np.random.default_rng(int(seed)); L=[]
    for l in open(WA+"/pieces.tsv"):
        m=l.rstrip("\n").split("\t")[4]; t=m.split(); A=np.array(t[8:20],float).reshape(3,4); c=A[:,:3]@(np.array(t[:3],float)+float(t[3])/2)+A[:,3]; d=1228.8/float(t[6])*abs(A[0,0]); a,b=(cells(W,os.path.basename(t[7]),c-d/2,d) for W in (WA,WB))
        if a[0]>0 and min(a[0],b[0])>=.8*max(a[0],b[0]): L.append((m,a,b))
    assert L,"no crop that both know"
    w=np.array([x[1][0] for x in L]); n=min(round(SH*N),len(L)); i=np.argsort(-np.log(r.random(len(L)))/w)[:n]; B=list(dict.fromkeys(l.rstrip("\n") for l in open(base) if not re.search(NOT,l,re.I))); j=r.permutation(len(B))[:N-n]; q=r.permutation(N)
    fa=[L[k][0] for k in i]; fb=[x.replace(WA+"/s/",WB+"/s/") for x in fa]; assert all(x!=y for x,y in zip(fa,fb)); rest=[B[k] for k in j]; assert len(rest)==N-n
    for s,F in (("a",fa+rest),("b",fb+rest)): open(f"{out}-{s}.lst","w",newline="\n").writelines(F[k]+"\n" for k in q)
    ink=lambda s: sum(L[k][s][1] for k in i)/sum(L[k][s][0] for k in i); print(f"{n} of {N} crops from {len(L)} that both know; ink of their known cells: A {ink(1):.3f}, B {ink(2):.3f}; the other {N-n} out of {len(B)} crops without {NOT}")
