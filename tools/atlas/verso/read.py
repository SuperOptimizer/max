"""read.py: the figures of the diary from strips/verso/out/{front,front90,versoatfront,verso,verso90}/c51.parquet"""
import numpy as np,json,pyarrow.parquet as pq; from scipy import ndimage as ndi; from scipy.spatial import cKDTree; from scipy.stats import rankdata
O="strips/verso/out/"; N=("v3","v4","st"); M={}; W=("front","front90","versoatfront","verso","verso90")
for w in W:
    r=pq.read_table(f"{O}{w}/c51.parquet").to_pylist()[0]; h,l=r["height"],r["width"]; y0,x0=r["top"],r["left"]; a={n:np.frombuffer(r[n+"_core"],"u1").reshape(h,l) for n in N}; k=np.min(list(a.values()),0)>0; M[w]={n:np.where(k,(v.astype("f4")-1)/254,np.nan) for n,v in a.items()}; M[w]["mean"]=np.nanmean([M[w][n] for n in N],0) if False else sum(M[w][n] for n in N)/3
f=8*9.596/9.362; q=np.load("strips/verso/back.npz"); R0,R1,C0,C1=q["at"]; H_,W_=map(int,open("new/1667/s.txt").read().split()[:2]); X=np.memmap("new/1667/s.xyz.f4","<f4","r",shape=(H_,W_,3)); G=np.array(np.memmap("new/1667/s.g.u8","u1","r",shape=(H_,W_))[R0:R1,C0:C1]); x=np.array(X[R0:R1,C0:C1])*2-.5
hb=np.zeros(G.shape,bool)
for b in json.load(open("strips/1667/hold.json")): hb|=((x>=b[:3])&(x<b[3:])).all(-1)
good=(G>=2)&~hb&np.isfinite(q["back"]); th=q["back"]-q["front"]
yy,xx=np.meshgrid(((np.arange(h)+y0)/f-R0).round().astype(int).clip(0,G.shape[0]-1),((np.arange(l)+x0)/f-C0).round().astype(int).clip(0,G.shape[1]-1),indexing="ij"); ok=good[yy,xx]; T=th[yy,xx]; px=(9.362e-4)**2
for w in W: ok&=np.isfinite(M[w]["mean"])
thick=ok&(T>=8); thin=ok&(T<8); print("counted %.1f cm2, 77 um and more %.1f"%(ok.sum()*px,thick.sum()*px))
F=np.nan_to_num(M["front"]["mean"],nan=1.); blank=ndi.maximum_filter(F,107)<.2; B=748; by,bx=np.meshgrid(np.arange(h)//B,np.arange(l)//B,indexing="ij"); bl=by*(l//B+1)+bx; nb=bl.max()+1; rng=np.random.default_rng(7)
def boot(num,den,blk,n=1000):
    a=np.bincount(blk,num,nb); d=np.bincount(blk,den,nb); i=rng.integers(0,nb,(n,nb)); return a.sum()/max(d.sum(),1),np.std(a[i].sum(1)/np.maximum(d[i].sum(1),1))
print("\n1. share over .5 where the front across is blank, % (the front itself there is under .2 by choice)")
for nm,g in (("all",ok),("77 um and more",thick),("thinner",thin)):
    k=g&blank; print(" ",nm,"%.1f cm2 blank"%(k.sum()*px)); 
    for w in W[2:]: print("    %-13s"%w," ".join("%s %.2f +- %.2f"%(n,*(100*v for v in boot((M[w][n][k]>.5).astype(float),np.ones(k.sum()),bl[k]))) for n in ("mean",)+N))
half=[ok&blank&(bx<bx.max()/2),ok&blank&(bx>=bx.max()/2)]
for w in W[2:]: print("   halves",w,["%.2f +- %.2f"%tuple(100*v for v in boot((M[w]["mean"][k]>.5).astype(float),np.ones(k.sum()),bl[k])) for k in half])
print("   ground over .5 in all, %:",{w:"%.2f"%(100*(M[w]["mean"][ok]>.5).mean()) for w in W})
# drawn lines
t=cKDTree(x.reshape(-1,3)); P=[]
for b in pq.ParquetFile("~/labels/data/stos/stos_ink_labels.parquet").iter_batches(512):
    for i in range(b.num_rows):
        if b["scroll"][i].as_py()!="PHerc1667" or b["grown"][i].as_py(): continue
        lb=b["label"][i].as_py()
        if lb not in("ink","no_ink","verso","verso_fibre"): continue
        a=(np.array(b["points_zyx"][i].as_py(),"f4")-1.5)/4; d,j=t.query(a,distance_upper_bound=16 if lb[0]=="v" else 7); e=np.isfinite(d)
        if e.mean()<.5: continue
        r,c=np.divmod(j[e],G.shape[1]); py=((r+R0)*f-y0).round().astype(int); pxx=((c+C0)*f-x0).round().astype(int); s=(py>=0)&(py<h)&(pxx>=0)&(pxx<l); py,pxx=py[s],pxx[s]; s=ok[py,pxx]
        if s.sum()>=5: P.append((lb,py[s],pxx[s]))
print("\n2. drawn lines in the counted ground:",{k:sum(p[0]==k for p in P) for k in ("ink","no_ink","verso","verso_fibre")})
def lines(w,n,lb,g): return [(np.mean(M[w][n][p[1],p[2]]),np.mean(M[w][n][p[1],p[2]]>.5),bl[p[1][0],p[2][0]]) for p in P if p[0]==lb and g[p[1],p[2]].mean()>.5]
def auc(a,b): r=rankdata(np.r_[a,b]); return (r[:len(a)].sum()-len(a)*(len(a)+1)/2)/(len(a)*len(b))
def bb(a,b,fn,n=600):
    A=np.array([z[0] for z in a]);AB=np.array([z[-1] for z in a]);C=np.array([z[0] for z in b]);CB=np.array([z[-1] for z in b]); o=[]
    for _ in range(n):
        i=rng.integers(0,nb,nb); wa=np.concatenate([np.flatnonzero(AB==u) for u in i]) if len(A) else []; wb=np.concatenate([np.flatnonzero(CB==u) for u in i])
        if len(wa)>5 and len(wb)>5: o.append(fn(A[wa.astype(int)],C[wb.astype(int)]))
    return fn(A,C),np.std(o)
for nm,g in (("all",ok),("77 um and more",thick),("thinner",thin)):
    print(" ",nm)
    for w in W: 
        o=[]
        for n in ("mean",)+N:
            a=lines(w,n,"ink",g); b=lines(w,n,"no_ink",g); s=bb([(q_[1],q_[2]) for q_ in a],[(q_[1],q_[2]) for q_ in b],lambda u,v:100*(u.mean()-v.mean())); A=bb([(q_[0],q_[2]) for q_ in a],[(q_[0],q_[2]) for q_ in b],auc); o.append("%s ink %.1f blank %.1f diff %.1f +- %.1f AUC %.3f +- %.3f"%(n,100*np.mean([q_[1] for q_ in a]),100*np.mean([q_[1] for q_ in b]),*s,*A))
        print("    %-13s"%w,"; ".join(o[:1])); print("                 ","; ".join(o[1:]))
# r of the back's map with the front's, at the same place and moved
g_=lambda a: ndi.uniform_filter(np.where(ok,a,0).astype("f4"),9)[4::9,4::9]; k=ndi.uniform_filter(ok.astype("f4"),9)[4::9,4::9]>.99; F9=g_(M["front"]["mean"]); u=.0843
print("\n   r with the front's map at the same place, and the front moved by 3 to 10 mm (200 lots): mean, sd, largest")
for w in W[1:]:
    V=g_(M[w]["mean"]); r0=np.corrcoef(V[k],F9[k])[0,1]; z=[]
    for _ in range(200):
        a=rng.uniform(0,2*np.pi); d=rng.uniform(3,10)/u; s=(int(d*np.sin(a)),int(d*np.cos(a))); Fm=np.roll(F9,s,(0,1)); km=k&np.roll(k,s,(0,1)); km[:max(s[0],0)]=0; km[:,:max(s[1],0)]=0; z.append(np.corrcoef(V[km],Fm[km])[0,1])
    kt=k&(ndi.uniform_filter(thick.astype("f4"),9)[4::9,4::9]>.99); print("    %-13s %.3f ; %.3f %.3f %.3f ; on thick ground %.3f"%(w,r0,np.mean(z),np.std(z),max(z),np.corrcoef(V[kt],F9[kt])[0,1]))
a,b=[bb([(q_[0],q_[2]) for q_ in lines(w,"mean","ink",ok)],[(q_[0],q_[2]) for q_ in lines(w,"mean","no_ink",ok)],auc) for w in ("front","front90")]; print("\n3. front %.3f +- %.3f, front turned %.3f +- %.3f"%(*a,*b))
for lb in ("verso","verso_fibre"):
    print("   lines of",lb,{w:"%.1f %% of points over .5 (%d lines)"%(100*np.mean([q_[1] for q_ in lines(w,"mean",lb,ok)] or [np.nan]),len(lines(w,"mean",lb,ok))) for w in W})
