# of the net's marks over .5 on the held-out columns: how many lie where V3, V4 and Studio all say blank (each < .35), near a tear, a dark patch or a hole (2 mm of unread ground of .25 mm2 and more) and elsewhere; start against 150,000. Statistics only
import sys,os,numpy as np; from scipy import ndimage as nd; D=os.path.abspath(sys.argv[1])+"/"   # (the folder of pts0211-*.npz, pts1447-*.npz)
sys.path.insert(0,os.path.expanduser("~/inkgen/atlas/strips")); from win import Strip   # (goes to its own folder)
r=np.random.default_rng(5)
for s,um in (("0211",74.9),("1447",69.12)):
    S=Strip(s); A,B=(np.load(D+f"pts{s}-{n}.npz") for n in ("start","c2-03")); X=[]
    for j in (0,1):
        t=A[f"tea_{j}"]; k0=[k for k in A.files if k.endswith(f"_{j}") and k[:4] not in("tea_","rows")]; k0=max(k0,key=lambda k:k[:6]=="start_"); a=A[k0]; b=B[[k for k in B.files if k.endswith(f"_{j}") and k[:4] not in("tea_","rows")][0]]; lo=A[f"rows_{j}"]; h,w=t.shape; f=S.f/2
        R=[]
        for n in ("v3","v4","st"):
            V=S.get(lo[1],lo[1]+w/2+1,lo[0],lo[0]+h/2+1,"core",(n,)); y=np.minimum(((np.arange(h)+.5)*f).astype(int),V.shape[0]-1); x=np.minimum(((np.arange(w)+.5)*f).astype(int),V.shape[1]-1); R.append(V[y][:,x])
        R=np.stack(R); m=R.mean(0); ok=(a>0)&(b>0)&np.isfinite(m); print(s,j,"the readers' mean against the label's: r %.3f"%np.corrcoef(m[ok&(t>1)],t[ok&(t>1)])[0,1],k0)
        miss=~np.isfinite(m); L,n=nd.label(miss); z=np.bincount(L.ravel()); z[0]=0; big=(z*(um/2000)**2>=.25)[L]; near=nd.distance_transform_edt(~big)*um/2000<=2; blank=(R<.35).all(0); ink=(R>=.45).all(0); q=int(4800/(um/2)); yy,xx=np.indices(t.shape); W=(yy//q*1000+xx//q)+j*10**6
        X.append(np.stack([W[ok],near[ok],blank[ok],ink[ok],a[ok]>127,b[ok]>127,m[ok]>=.43,(R>=.45).any(0)[ok]]).astype(np.int64))
    X=np.concatenate(X,1); W=np.unique(X[0],return_inverse=True)[1]; near,blank,ink,a,b,hi,anyi=(X[i].astype(bool) for i in range(1,8)); op=~blank&~ink; nW=W.max()+1; c=lambda q: np.bincount(W[q],minlength=nW).astype(float)
    def say(nm,num,den):
        P,Q=c(num),c(den); I=r.integers(0,nW,(400,nW)); v=P[I].sum(1)/np.maximum(Q[I].sum(1),1); print("   %-66s %.3f +- %.3f"%(nm,P.sum()/Q.sum(),v.std()))
    al=np.ones(len(W),bool); print(f"PHerc{s}: {len(W)*(um/20000)**2:.1f} cm2 in {nW} places"); say("ground near a tear, hole or dark patch",near,al); say("ground where all three say blank",blank,al); say("ground where all three say ink",ink,al); say("readers' ink (all three) near a tear: share of that ground",ink&near,near); say("readers' ink elsewhere: share of that ground",ink&~near,~near)
    for n,m in (("start",a),("150,000",b)):
        print("  ",n); say("ground marked over .5",m,al); say("of its marks: all three readers say blank",m&blank,m); say("of its marks: the readers do not agree",m&~blank&~ink,m); say("of its marks: all three say ink",m&ink,m); say("of its marks on disputed ground: the readers' mean on the ink side",m&op&hi,m&op); say("   (of all disputed ground)",op&hi,op); say("of its marks on disputed ground: one reader at least says ink",m&op&anyi,m&op); say("   (of all disputed ground)",op&anyi,op); say("of the marks on blank ground: near a tear",m&blank&near,m&blank); say("blank ground near a tear that is marked",m&blank&near,blank&near); say("blank ground elsewhere that is marked",m&blank&~near,blank&~near); say("readers' ink that is marked, near a tear",m&ink&near,ink&near); say("readers' ink that is marked, elsewhere",m&ink&~near,ink&~near)
