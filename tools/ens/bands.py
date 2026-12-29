# bands.py (ARM = the folder of the maps' pictures, TEA = the readers' maps of the turns): how fine is what the net agrees with the readers on? Correlation of each map with the training label band by band (differences of Gaussians), on the held-out turns 2 and 4 of PHerc0211 and, beside them, the trained ones; and the blur of the label that each map resembles most
import os,numpy as np; from scipy import ndimage as nd
W=os.environ["ARM"]+"/"; PX=37.45e-3; L=np.load(W+"pic-label.npz"); T=np.load(os.environ["TEA"]); print({k:T[k].shape for k in T.files}); C0=int(T["C0"]); RUN=[(2845,3183),(3251,3600),(3689,4057),(4151,4532),(4638,5030),(5161,5558)]
def lab(i): v=L[f"label_{i}"].astype("f4"); return np.where(v>0,(v-1)/254,np.nan)
def tea(i,k=0):
    a,b=RUN[i]; v=T["O"][k][:,(a-C0)*4:(b+1-C0)*4]; v=v[:v.shape[0]//2*2,:v.shape[1]//2*2]; e=v>0; f=np.where(e,(v.astype("f4")-1)/254,0); s=lambda x: x[::2,::2]+x[1::2,::2]+x[::2,1::2]+x[1::2,1::2]; n=s(e.astype("f4")); return np.where(n>2,s(f)/np.maximum(n,1),np.nan)
def net(n,i): v=np.load(W+f"pic-{n}.npz")[f"{n}_{i}"].astype("f4"); return np.where(v>0,(v-1)/254,np.nan)
def g(v,s): e=np.isfinite(v); w=nd.gaussian_filter(e.astype("f4"),s); return np.where(e,nd.gaussian_filter(np.where(e,v,0),s)/np.maximum(w,1e-3),np.nan)
S=[.05,.1,.2,.4,.8,1.6]; R0,R1=0,1450
def corr(P): a=np.concatenate([p[0] for p in P]); b=np.concatenate([p[1] for p in P]); return float(np.corrcoef(a,b)[0,1])
for name,runs in (("held-out turns",(2,4)),("trained turns",(0,5))):
    X={i:lab(i) for i in runs}; print("==",name); print("map            all | bands in mm (sigma)  "+"  ".join(f"{a}-{b}" for a,b in zip(S,S[1:]))+" | most like the label blurred by sigma")
    for n in ("tea","last","A20000","B20000","C20000","s16000","heart"):
        try: Y={i:(tea(i) if n=="tea" else net(n,i)) for i in runs}
        except Exception as x: print(n,"-",x); continue
        F={}
        for i in runs:
            h,w=min(X[i].shape[0],Y[i].shape[0]),min(X[i].shape[1],Y[i].shape[1]); a,b=X[i][:h,:w].copy(),Y[i][:h,:w].copy(); e=np.isfinite(a)&np.isfinite(b); a[~e]=np.nan; b[~e]=np.nan; F[i]=(a,b,e)
        al=corr([(a[e],b[e]) for a,b,e in F.values()]); G={i:[(g(a,s/PX),g(b,s/PX)) for s in S] for i,(a,b,e) in F.items()}
        B=[corr([((G[i][k][0]-G[i][k+1][0])[F[i][2]],(G[i][k][1]-G[i][k+1][1])[F[i][2]]) for i in runs]) for k in range(len(S)-1)]
        C=[(corr([(g(F[i][0],s/PX)[F[i][2]],F[i][1][F[i][2]]) for i in runs]),s) for s in (.02,.1,.2,.4,.8)]; m=max(C)
        print(f"{n:12s} {al:.3f} | "+"  ".join(f"{x:7.3f}" for x in B)+f" | {m[1]} mm (r {m[0]:.3f})")
print('== the readers between themselves, held-out turns: each one against the mean of the other two')
runs=(2,4); Z={(k,i):tea(i,k) for k in (1,2,3) for i in runs}
for k in (1,2,3):
    o=[q for q in (1,2,3) if q!=k]; F={}
    for i in runs: a=(Z[o[0],i]+Z[o[1],i])/2; b=Z[k,i].copy(); e=np.isfinite(a)&np.isfinite(b); a[~e]=np.nan; b[~e]=np.nan; F[i]=(a,b,e)
    G={i:[(g(a,s/PX),g(b,s/PX)) for s in S] for i,(a,b,e) in F.items()}; print("reader",k,"all %.3f |"%corr([(a[e],b[e]) for a,b,e in F.values()]),"  ".join("%.3f"%corr([((G[i][q][0]-G[i][q+1][0])[F[i][2]],(G[i][q][1]-G[i][q+1][1])[F[i][2]]) for i in runs]) for q in range(len(S)-1)),flush=True)
