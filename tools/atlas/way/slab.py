"""slab.py ID [ID..]: of a strip that was read (new/ID/d plan, strips/ID/maps): cm2 of papyrus in the held-out slab under the bar (spec.json: top "A:B"), how much of it is clear of held-out and taught places (hold.json, 3 mm round them), and of that the ground where the three nets show writing: cells of 3 mm of which 5 to 45 in a hundred pixels are over .5 in the mean of the three (more: a dark patch, not writing). By node: grades 2 and 3 off the grit"""
import sys,os,json,numpy as np
sys.path[:0]=["strips"]; os.chdir(os.path.expanduser("~")+"/inkgen/atlas"); from win import Strip
for i in sys.argv[1:]:
    J=json.load(open(f"strips/{i}/spec.json")); a,b=(int(v) for v in (str(J["top"])+":999999").split(":")[:2]); H,W=map(int,open(f"new/{i}/s.txt").read().split()[:2]); um=J["um"]; A=(8*um*1e-4)**2
    P=f"strips/{i}/slab-ground.npz"   # (kept, so that the big layer of places need not stay)
    if os.path.exists(P): z=np.load(P); S,C=(np.unpackbits(z[k],count=H*W).reshape(H,W).astype(bool) for k in "SC")
    else:
        X=np.memmap(f"new/{i}/s.xyz.f4","f4","r",shape=(H,W,3)); g=np.memmap(f"new/{i}/s.g.u8","u1","r",shape=(H,W)); q=np.memmap(f"new/{i}/s.grit.u8","u1","r",shape=(H,W)); B=np.array(json.load(open(f"strips/{i}/hold.json")) if os.path.exists(f"strips/{i}/hold.json") else [],float).reshape(-1,6)
        S=np.zeros((H,W),bool); C=S.copy()
        for c in range(0,W,2000):
            x=np.array(X[:,c:c+2000])*2-.5; m=(g[:,c:c+2000]>1)&(q[:,c:c+2000]==0)&(x[...,0]>=a)&(x[...,0]<b); S[:,c:c+2000]=m; k=np.argwhere(m); p=x[m]; o=np.zeros(len(p),bool)
            for h in B: o|=((p>=h[:3])&(p<=h[3:])).all(1)
            C[k[~o,0],c+k[~o,1]]=True
        np.savez_compressed(P,S=np.packbits(S),C=np.packbits(C))
    st=Strip(i,f"strips/{i}/maps"); n=round(3000/um/8); wr=[0.,0.]; seen=dark=0.; r=np.flatnonzero(C.any(1)); r0,r1=r[0]//n*n,min(H//n,r[-1]//n+1)*n; L=[]
    for c in range(0,W-n,n*60):
        e=min(c+n*60,W//n*n); M=C[r0:r1,c:e]
        if not M.any(): continue
        P=st.get(c,e,r0,r1); ny,nx=(r1-r0)//n,(e-c)//n; y=(np.arange(P.shape[0])*ny//P.shape[0]).astype(int); x=(np.arange(P.shape[1])*nx//P.shape[1]).astype(int); y1=np.minimum((np.arange(P.shape[0])/st.f).astype(int),r1-r0-1); x1=np.minimum((np.arange(P.shape[1])/st.f).astype(int),e-c-1)
        ok=np.isfinite(P)&M[y1][:,x1]; j=(y[:,None]*nx+x[None]); k=np.bincount(j[ok],minlength=ny*nx); o=np.bincount(j[ok&(np.nan_to_num(P)>.5)],minlength=ny*nx); full=n*n*st.f**2; use=k>=.3*full; sh=np.where(use,o/np.maximum(k,1),0); px=(9.362e-4)**2; seen+=k.sum()*px; w=use&(sh>=.05)&(sh<.45); wr[0]+=k[w].sum()*px; wr[1]+=o[w].sum()*px; dark+=k[use&(sh>=.45)].sum()*px
    print(i,f"slab z {a} to {b} | papyrus {S.sum()*A:.1f} cm2 | clear of taught and held-out places {C.sum()*A:.1f} | of that read so far {seen:.1f} | cells of 3 mm with 5 to 45 % ink: {wr[0]:.1f} cm2, ink itself {wr[1]:.2f} | darker patches {dark:.1f}",flush=True); np.save(f"strips/{i}/slab.npy",np.packbits(C))
