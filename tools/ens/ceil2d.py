"""ceil2d.py [STEP 3]: how well does each teacher order what the other two say? maps3's sheets by papyrus, in the reading order that the label volumes took (ens2.py FWD), pixels of 2 x 2 as mean2.py; the target is made as a label volume is: the mean of the other two stretched between their own cutoffs (V3, V4 .28 to .64, Studio .21 to .85), ink over .5, blank to .05"""
import sys,os,glob,numpy as np; from concurrent.futures import ProcessPoolExecutor
R=os.path.expanduser("~/labels/out/maps3/"); FWD={"P172","P172b","PHerc1585p","PHerc1592p"}; CUT={"v3":(.28,.64),"v4":(.28,.64),"st":(.21,.85)}; ST=int(sys.argv[1]) if len(sys.argv)>1 else 3; N=("v3","v4","st")
def one(f):
    s=f.replace("\\","/").split("/")[-2]; q=np.load(f); x="" if s in FWD else "r"; V={}
    for k in N:
        if k+x not in q.files: return None
        v=q[k+x]; H,W=v.shape; T=2*ST; A=[v[i:H//2*2:T,j:W//2*2:T] for i in (0,1) for j in (0,1)]; h=min(a.shape[0] for a in A); w=min(a.shape[1] for a in A); A=np.stack([a[:h,:w] for a in A]); del v; n=(A>0).sum(0); V[k]=np.where(n>1,(A.astype(np.int32)-(A>0)).sum(0)/np.maximum(n,1)/254,-1).astype(np.float32)
    ok=np.all([v>=0 for v in V.values()],0); o=np.zeros((5,2,256),np.int64)
    if not ok.any(): return s,o
    V={k:v[ok] for k,v in V.items()}; b=lambda p: np.clip(p*255,0,255).astype(int)
    def tgt(ks): lo=np.mean([CUT[k][0] for k in ks]); hi=np.mean([CUT[k][1] for k in ks]); t=(np.mean([V[k] for k in ks],0)-lo)/(hi-lo); return t>.5,t<=.05
    for i,k in enumerate(N): a,c=tgt([j for j in N if j!=k]); o[i,0]+=np.bincount(b(V[k][a]),minlength=256); o[i,1]+=np.bincount(b(V[k][c]),minlength=256)
    a,c=tgt(N); o[3,0]=np.bincount(b(V["v3"][a]),minlength=256); o[3,1]=np.bincount(b(V["v3"][c]),minlength=256); o[4,0,0]=ok.sum(); o[4,0,1]=a.sum(); o[4,0,2]=c.sum(); return s,o
auc=lambda p,q: (p*(np.cumsum(q)-q/2.)).sum()/max(float(p.sum())*q.sum(),1)
if __name__=="__main__":
    F=[f for d in sorted(os.listdir(R)) if d[0]!="K" for f in sorted(glob.glob(R+d+"/*.npz"))]; S={}
    with ProcessPoolExecutor(3) as e:
        for r in e.map(one,F):
            if r: S[r[0]]=S.get(r[0],0)+r[1]
    print("%-14s %9s  ink   blank  between |  V3    V4   Studio  mean | V3 against the mean of all three"%("papyrus","pixels")); M=[]
    for s,o in S.items(): v=[auc(o[i,0],o[i,1]) for i in range(4)]; n=o[4,0]; M.append(v); print("%-14s %9d %5.1f %5.1f %5.1f    | %.3f %.3f %.3f  %.3f | %.3f"%(s,n[0],100*n[1]/n[0],100*n[2]/n[0],100-100*(n[1]+n[2])/n[0],*v[:3],np.mean(v[:3]),v[3]))
    m=np.mean(M,0); print("mean of %d papyri: %.3f %.3f %.3f  %.3f | %.3f"%(len(M),*m[:3],m[:3].mean(),m[3]))
