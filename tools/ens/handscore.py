"""handscore.py MAPS.npz LABEL.zarr NAME ..: maps of one surface against hand labels that lie in a volume. MAPS: zyx (nodes, voxels of LABEL), grade, px_per_node q (pixel (qa, qb) lies on node (a, b)), and u8 maps NAME (1 + 254 p, 0 not read). The label is the one within 3 voxels under to 2 over the surface.
Prints the AUC with an error drawn again over places of 3 mm, the last NAME taken from the first as a pair, the shift that fits best, and each map's mean by its distance from the edge of the hand ink. The nets may have learnt from these labels: say so beside the score"""
import json,os,sys,numcodecs,numpy as np; from scipy import ndimage as nd
f,lab,*names=sys.argv[1:]; z=np.load(f); q=int(z["px_per_node"]); um=float(z["um"]); h=q//2; H,W=(v//h for v in z[names[0]].shape); X=z["zyx"].astype("f8"); g=z["grade"]; S=np.linalg.norm(np.diff(X,axis=0),axis=-1); S=float(np.median(S[np.isfinite(S)&(S>0)])); cell=um*S/2/1000   # mm
def vol(d,p):
    J=json.load(open(d+"/.zarray")); n=np.array(J["chunks"]); C=numcodecs.get_codec(J["compressor"]); k=np.rint(p).astype(np.int64); c=k//n; key=c@np.array([1<<40,1<<20,1]); o=np.argsort(key,kind="stable"); st=np.r_[np.unique(key[o],return_index=True)[1],len(o)]; out=np.zeros(len(p),np.uint8)
    for a,b in zip(st[:-1],st[1:]):
        I=o[a:b]; e=c[I[0]]; w=d+"/"+J.get("dimension_separator",".").join(map(str,e))
        if os.path.exists(w): r=k[I]-e*n; out[I]=np.frombuffer(C.decode(open(w,"rb").read()),np.uint8).reshape(n)[tuple(r.T)]
    return out
def half(m): m=m[:H*h,:W*h]; e=(m>0).reshape(H,h,W,h).sum((1,3)); return np.where(e>=h*h*3//4,np.where(m>0,(m.astype("f4")-1)/254,0).reshape(H,h,W,h).sum((1,3))/np.maximum(e,1),np.nan)
M={k:half(z[k]) for k in names}; I,J=np.meshgrid(((np.arange(H)+.5)*h-.5)/q,((np.arange(W)+.5)*h-.5)/q,indexing="ij"); a,b=I.astype(int),J.astype(int); ok=(a+1<X.shape[0])&(b+1<X.shape[1]); a,b=np.minimum(a,X.shape[0]-2),np.minimum(b,X.shape[1]-2); u,v=(I-a)[...,None],(J-b)[...,None]
P=(X[a,b]*(1-u)+X[a+1,b]*u)*(1-v)+(X[a,b+1]*(1-u)+X[a+1,b+1]*u)*v; N=np.cross(X[a,b+1]-X[a,b],X[a+1,b]-X[a,b]); N/=np.maximum(np.linalg.norm(N,axis=-1,keepdims=True),1e-6); ok&=np.minimum.reduce([g[a,b],g[a+1,b],g[a,b+1],g[a+1,b+1]])>0
for m in M.values(): ok&=np.isfinite(m)
ok&=np.isfinite(P).all(-1); L=np.zeros((6,H,W),"u1")
for i,k in enumerate(range(-3,3)): L[i][ok]=vol(lab,(P+k*N)[ok])
ink=(L>127).any(0); blank=(L>0).any(0)&~ink; K=np.nonzero(ink|blank); t=ink[K]; w=round(3/cell); _,pl=np.unique((K[0]//w)*100000+K[1]//w,return_inverse=True); n=pl.max()+1
print("%.1f cm2 read by all, %.2f cm2 with a hand label, ink %.2f; %d places of 3 mm; a cell %.1f um"%(ok.sum()*cell**2/100,len(t)*cell**2/100,ink.sum()*cell**2/100,n,cell*1000))
B=lambda m,s=(0,0): np.clip(np.rint(np.nan_to_num(np.roll(m,(-s[0],-s[1]),(0,1))[K])*200),0,200).astype(int); auc=lambda h: (h[1]*(np.cumsum(h[0])-h[0]/2)).sum()/(h[0].sum()*h[1].sum())
R={k:np.stack([np.bincount(pl[t==c]*201+B(m)[t==c],minlength=n*201).reshape(n,201) for c in (False,True)]).astype(float) for k,m in M.items()}; r=np.random.default_rng(0); D=np.array([[auc((x*y[None,:,None]).sum(1)) for x in R.values()] for y in (np.bincount(r.integers(0,n,n),minlength=n) for _ in range(500))])
for i,(k,x) in enumerate(R.items()):
    F={(p,s):auc(np.stack([np.bincount(B(M[k],(p,s))[t==c],minlength=201) for c in (False,True)]).astype(float)) for p in range(-3,4) for s in range(-3,4)}; at=max(F,key=F.get); m=M[k][K]; print("%-12s %.3f+-%.3f; best moved by %s: %.3f; over .5: hand ink %.2f, hand blank %.2f"%(k,auc(x.sum(1)),D[:,i].std(),at,F[at],(m[t]>.5).mean(),(m[~t]>.5).mean()))
print("%s less %s %+.3f+-%.3f"%(names[0],names[-1],auc(R[names[0]].sum(1))-auc(R[names[-1]].sum(1)),(D[:,0]-D[:,-1]).std()))
s=np.where(ink,.5-nd.distance_transform_edt(~blank),nd.distance_transform_edt(~ink)-.5)[K]*cell; e=np.array([-.4,-.2,-.1,0,.1,.2,.3,.4,.6,1.]); print("mm from the edge (- in ink)"," ".join("%5.2f"%x for x in (e[1:]+e[:-1])/2))
for k,m in M.items(): print("%-27s"%k," ".join("%5.2f"%m[K][(s>=x)&(s<y)].mean() for x,y in zip(e[:-1],e[1:])))
