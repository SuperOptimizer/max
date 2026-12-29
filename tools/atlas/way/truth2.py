import os; os.chdir(os.path.expanduser("~/inkgen/atlas")); import numpy as np
R=np.load("strips/1667cn/truth.npy"); names=("canonical 2.4 um","V3","V4","Studio","mean of three"); M=np.c_[R[:,3:7],R[:,4:7].mean(1)]; t=R[:,2]>.5; cm=8e-4*9.596; pl=np.unique((R[:,0]*cm/.3).astype(int)*100000+(R[:,1]*cm/.3).astype(int),return_inverse=True)[1]; n=pl.max()+1; rng=np.random.default_rng(0)
auc=lambda h:(h[1]*(np.cumsum(h[0])-h[0]/2)).sum()/(h[0].sum()*h[1].sum())
def table(k):
    p=np.unique(pl[k],return_inverse=True)[1]; m=p.max()+1; tt=t[k]; B=[np.clip(np.rint(M[k,j]*200),0,200).astype(int) for j in range(5)]; H=[np.stack([np.bincount(p[tt==c]*201+b[tt==c],minlength=m*201).reshape(m,201) for c in (False,True)]).astype(float) for b in B]; W=[np.bincount(rng.integers(0,m,m),minlength=m) for _ in range(300)]; D=np.array([[auc((x*w[None,:,None]).sum(1)) for x in H] for w in W]); A=[auc(x.sum(1)) for x in H]; return m,A,D,[((M[k,j][tt]>.5).mean(),(M[k,j][~tt]>.5).mean()) for j in range(5)]
m,A,D,O=table(np.ones(len(t),bool)); print("%.2f cm2, ink %.2f, %d places of 3 mm"%(len(t)*(4*9.362e-4)**2,t.mean(),m))
for j,nm in enumerate(names): print("%-18s AUC %.3f +- %.3f | over .5: hand ink %.2f, hand blank %.2f"%(nm,A[j],D[:,j].std(),*O[j]))
print("canonical less mean %+.3f +- %.3f"%(A[0]-A[4],(D[:,0]-D[:,4]).std()))
seg=np.load("strips/1667/team/seg.npy",mmap_mode="r"); print("seg",seg.shape,seg.dtype); L=[l.split("\t")[0] for l in open("strips/1667/team/list.tsv")]; print(L[:3]); s=np.asarray(seg).reshape(1486,-1)[R[:,0].astype(int),R[:,1].astype(int)]
for v in np.unique(s):
    k=s==v
    if k.sum()<1500 or t[k].sum()<200 or (~t[k]).sum()<200: continue
    m,A,D,O=table(k); print("seg %3d %5.2f cm2 cm %5.1f..%5.1f ink %.2f places %3d | canonical %.3f+-%.3f mean3 %.3f+-%.3f | less %+.3f+-%.3f | over .5 canonical %.2f/%.2f mean3 %.2f/%.2f"%(v,k.sum()*(4*9.362e-4)**2,R[k,1].min()*cm,R[k,1].max()*cm,t[k].mean(),m,A[0],D[:,0].std(),A[4],D[:,4].std(),A[0]-A[4],(D[:,0]-D[:,4]).std(),*O[0],*O[4]))
