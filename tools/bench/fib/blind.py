"""blind.py cut W.wide.json N SEED: cuts for the test of the side (docs/fibre.md, 14): N joins by lot, each at four heights, 1 cm to either side of the thick band; half of them mirrored by lot, the key written to blind.key.json and not printed
   blind.py show PIC: one picture a join, b0.png ..  | blind.py key ANSWERS: the answers (l, r, -) unmirrored and counted"""
import sys, json, numpy as np
R4=(330,780,2000,2400); LO,HI=-16,40; CMC=.00749; h,w=2768,133039
def cut():
    A=json.load(open(sys.argv[2])); C=[o for o in A if o["counts"]]; N,seed=int(sys.argv[3]),int(sys.argv[4]); top=int(sys.argv[5]); g=np.random.default_rng(seed); X=np.memmap("s.xyz.f4","f4","r",shape=(h,w,3)); cen=np.nanmedian(X[::97,:4000:41],(0,1))[1:]; W=int(4.4/CMC); L=[]; K=[]
    C.sort(key=lambda o:o["rank"]); pick=[C[i] for i in g.permutation(min(top,len(C)))[:N]]; mid=np.array([np.median(o["core"]) for o in C]); lo_,hi_=float(sys.argv[6]),float(sys.argv[7]); ctl=[]
    while len(ctl)<N:
        c=g.uniform(lo_,hi_); 
        if abs(mid-c).min()<4 or any(abs(np.median(o["core"])-c)<4 for o in ctl): continue
        k=C[int(g.integers(len(C)))]; ctl.append(dict(rank=-1,width=k["width"],rows=k["rows"],core=[c]*len(k["rows"])))
    O=pick+ctl; O=[O[i] for i in g.permutation(len(O))]
    from scipy.ndimage import gaussian_filter
    for o in O:
        fl=bool(g.integers(2)); K.append(dict(real=o["rank"]>=0,rank=o["rank"],mirror=fl,cm=float(np.median(o["core"])),width=o["width"]*.0974))
        for r in R4:
            c=float(np.interp(r,o["rows"],o["core"])); a=int((c+o["width"]*.0974/2)/CMC)-W//2; lo,hi=max(a-24,0),min(a+W+24,w); p=np.asarray(X[r-10:r+11,lo:hi]).astype("f4"); ok=np.isfinite(p[...,:1]); k=gaussian_filter(ok.astype("f4"),(3,4,0)); s=gaussian_filter(np.where(ok,p,0),(3,4,0))/np.maximum(k,1e-3); n=np.cross(np.gradient(s,axis=0)[10],np.gradient(s,axis=1)[10]); n/=np.linalg.norm(n,axis=1)[:,None]+1e-9; q=p[10]
            if np.nanmedian(((q[:,1:]-cen)*n[:,1:]).sum(1))<0: n=-n
            t=np.clip(np.arange(W*4)/4+a-lo,0,hi-lo-2); i=t.astype(int); f=(t-i)[:,None]; P=q[i]*(1-f)+q[i+1]*f; M=n[i]*(1-f)+n[i+1]*f; d=np.arange(LO,HI,2)/2; S=P[None]+d[:,None,None]*M[None]; S=S[:,::-1] if fl else S; L+=[S,np.full((4,)+S.shape[1:],np.nan)]
    S=np.concatenate(L).astype("f4"); S.tofile("blind.xyz.f4"); np.where(np.isfinite(S[...,0]),3,0).astype("u1").tofile("blind.g.u8"); open("blind.txt","w").write(f"{S.shape[0]} {S.shape[1]} 0 0 4.0\n"); json.dump(K,open("blind.key.json","w")); print("cuts",len(O),S.shape)
def show():
    from PIL import Image; P=np.fromfile(sys.argv[2],"u1"); d=(HI-LO)//2+4; W=int(4.4/CMC)*4*2; P=P.reshape(-1,W); n=P.shape[0]//(2*d*4)
    for j in range(n):
        o=np.full((4*170,1600),255,"u1")
        for i in range(4): q=P[(j*4+i)*2*d:(j*4+i)*2*d+2*(d-4)]; l,u=np.percentile(q[q>0],(1,99.5)) if (q>0).any() else (0,1); o[i*170:i*170+165]=np.asarray(Image.fromarray(((q.astype("f4")-l)/(u-l)*255).clip(0,255).astype("u1")).resize((1600,165),Image.LANCZOS))
        Image.fromarray(o).save(f"b{j}.png")
    print(n)
def key():
    """answers: one letter a picture, n: no second sheet begins or ends here, l / r: it does, and the upper sheet's edge looks to the left / right, y: it does, side not to be told"""
    K=json.load(open(sys.argv[3] if len(sys.argv)>3 else "blind.key.json")); y=[]
    for i,(k,v) in enumerate(zip(K,sys.argv[2])): s={"l":"core","r":"rim"}.get(v,v); s={"core":"rim","rim":"core"}.get(s,s) if k["mirror"] else s; y.append((k["real"],v!="n",s)); print(i,"counted, rank %d"%k["rank"] if k["real"] else "by lot","%.1f cm wide %.1f"%(k["cm"],k["width"]),"yes" if v!="n" else "no",s if v in "lr" else "")
    r=[a[1] for a in y if a[0]]; c=[a[1] for a in y if not a[0]]; print("yes at counted places %d of %d, at others %d of %d"%(sum(r),len(r),sum(c),len(c)),"sides",{q:sum(a[2]==q and a[0] for a in y) for q in ("core","rim")})
{"cut":cut,"show":show,"key":key}[sys.argv[1]]()
