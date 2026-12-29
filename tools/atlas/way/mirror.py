"""mirror.py learn | judge ID [CM0 CM1 [ROW0 ROW1]]: is the writing on a strip drawn the right way round? A linear judge learnt from the shapes of PHerc1667's known columns: as they are against mirrored, upside down, turned"""
import sys,os; sys.path[:0]=["strips"]; from win import *; from scipy import ndimage as ndi; from concurrent.futures import ProcessPoolExecutor
px=9.362e-4; OPS=dict(drawn=lambda a:a,mirrored=lambda a:a[...,::-1],upside=lambda a:a[...,::-1,:],turned=lambda a:a[...,::-1,::-1])
def tile(a):
    N,x0,x1,side=a; s=Strip(N); T,L,W,H=s.B.T; hit=(L<x1+500)&(L+W>x0-500); o=[]
    if not hit.any(): return o
    y0,y1=int(T[hit].min()),int((T+H)[hit].max()); X0=max(0,x0-500); V=s.px(X0,x1+500,y0,y1,side); k=np.isfinite(V)
    if not k.any(): return o
    V=V[:,::-1]; k=k[:,::-1]; g=ndi.gaussian_filter(np.where(k,V,0),3)/np.maximum(ndi.gaussian_filter(k.astype("f4"),3),1e-3); m=(g>.5)&k; L_,n=ndi.label(m); edge=ndi.binary_dilation(~k,iterations=4); bad=set(np.unique(L_[edge&(L_>0)]).tolist())
    for j,z in enumerate(ndi.find_objects(L_)):
        h,w=z[0].stop-z[0].start,z[1].stop-z[1].start; xc=X0+V.shape[1]-1-(z[1].start+w/2); yc=y0+z[0].start+h/2
        if not (120<=h<=360 and 50<=w<=420) or not x0<=xc<x1: continue
        q=(L_[z]==j+1); cut=(edge[z]&q).sum()
        if cut>12: continue
        f=20/h; e=max(h,w); yy,xx=np.meshgrid((np.arange(24)-11.5)/f+(h-1)/2,(np.arange(24)-11.5)/f+(w-1)/2,indexing="ij"); o.append((yc,xc,h,w,ndi.map_coordinates(ndi.gaussian_filter(q.astype("f4"),.4/f),[yy,xx],order=1,cval=0).astype("f4")))
    return o
def shapes(N,a,b,side="core",rows=None):
    f=f"strips/{N}/tmp/shapes-{a}-{b}-{side}-{len(glob.glob(f'strips/{N}/maps/*.parquet'))}.npz"; os.makedirs(os.path.dirname(f),exist_ok=True)
    if not os.path.exists(f):
        J=[(N,x,min(x+4000,int(b/px)),side) for x in range(int(a/px),int(b/px),4000)]
        with ProcessPoolExecutor(6) as e: o=[r for v in e.map(tile,J) for r in v]
        np.savez(f,p=np.array([r[:4] for r in o],"f4").reshape(-1,4),q=np.array([r[4] for r in o],"f4").reshape(-1,24,24))
    z=np.load(f); p,q=z["p"],z["q"]
    if rows: k=(p[:,0]>rows[0]*8)&(p[:,0]<rows[1]*8); p,q=p[k],q[k]
    return p,q
def learn(q,lam=30.):   # ridge: +1 as it is, -1/3 each other way; a part that all four ways share teaches nothing
    A=np.concatenate([o(q).reshape(len(q),-1) for o in OPS.values()]); y=np.repeat([1.,-1/3,-1/3,-1/3],len(q)); mu=A.mean(0); A=A-mu; return np.linalg.solve(A.T@A+lam*np.eye(A.shape[1]),A.T@y),mu
def judge(w,p,q,n=10000,seed=0):
    S={k:(o(q).reshape(len(q),-1)-w[1])@w[0] for k,o in OPS.items()}; M={k:float(v.mean()) for k,v in S.items()}; best=max(M,key=M.get); g=np.unique((p[:,1]//800).astype(int)*10000+(p[:,0]//800).astype(int),return_inverse=True)[1]; rng=np.random.default_rng(seed); R={}
    for k in S:
        if k==best: continue
        d=np.bincount(g,S[best]-S[k]); R[k]=float(((rng.choice([-1,1],(n,len(d)))@d)>=d.sum()).mean())
    return len(q),len(set(g.tolist())),best,{k:round(v,3) for k,v in M.items()},{k:round(v,4) for k,v in R.items()}
KN=((35,100),(105,142))
def theirs():   # shapes of the organisers' maps of PHerc1667 as they lie on our strip, a node a pixel
    f="strips/1667/tmp/shapes-theirs.npz"
    if not os.path.exists(f):
        J=json.load(open("new/1667/d/strip.json")); T=np.load("strips/1667/team/theirs.npy").reshape(J["h"],J["w"]); u=8*J["um"]/9.362; k=T>0; V=np.where(k,(T.astype("f4")-1)/254,0)[:,::-1]; k=k[:,::-1]; g=ndi.gaussian_filter(V,.6)/np.maximum(ndi.gaussian_filter(k.astype("f4"),.6),1e-3); m=(g>.5)&k; L_,n=ndi.label(m); edge=ndi.binary_dilation(~k); p=[]; q=[]
        for j,z in enumerate(ndi.find_objects(L_)):
            h,w=z[0].stop-z[0].start,z[1].stop-z[1].start
            if not (120/u<=h<=360/u and 50/u<=w<=420/u): continue
            c=(L_[z]==j+1)
            if (edge[z]&c).sum()>2: continue
            f_=20/h; yy,xx=np.meshgrid((np.arange(24)-11.5)/f_+(h-1)/2,(np.arange(24)-11.5)/f_+(w-1)/2,indexing="ij"); q.append(ndi.map_coordinates(ndi.gaussian_filter(np.pad(c,2).astype("f4"),.4/f_),[yy+2,xx+2],order=1,cval=0).astype("f4")); p.append(((z[0].start+h/2)*u,(J["w"]-1-(z[1].start+w/2))*u,h*u,w*u))
        np.savez(f,p=np.array(p,"f4"),q=np.array(q,"f4"))
    z=np.load(f); return z["p"],z["q"]
if __name__=="__main__":
    P,Q=map(np.concatenate,zip(*[shapes("1667",a,b) for a,b in KN])); PT,QT=theirs(); print("organisers' maps:",len(QT),"shapes")
    if sys.argv[1]=="learn":
        o=np.argsort(P[:,1]); B=np.array_split(o,5); allp=[]; allS=[]; print("1667:",len(Q),"shapes")
        good=0; D={k:[] for k in OPS}
        for b in B:
            lo,hi=P[b,1].min()-1100,P[b,1].max()+1100; t=(PT[:,1]<lo)|(PT[:,1]>hi); w=learn(QT[t]); r=judge(w,P[b],Q[b]); good+=r[2]=="drawn"; print("  %.0f to %.0f cm"%(P[b,1].min()*px,P[b,1].max()*px),*r)
            for k,f in OPS.items(): D[k].append((f(Q[b]).reshape(len(b),-1)-w[1])@w[0])
        D={k:np.concatenate(v) for k,v in D.items()}; pp=P[np.concatenate(B)]; g=np.unique((pp[:,1]//800).astype(int)*10000+(pp[:,0]//800).astype(int),return_inverse=True)[1]; rng=np.random.default_rng(1); print("all, each judged by the others:",{k:round(float(v.mean()),3) for k,v in D.items()},{k:float(((rng.choice([-1,1],(10000,g.max()+1))@(d:=np.bincount(g,D["drawn"]-D[k])))>=d.sum()).mean()) for k in OPS if k!="drawn"},"right in",good,"of 5")
    else:
        N=sys.argv[2]; a,b=(float(v) for v in sys.argv[3:5]) if len(sys.argv)>4 else (0,json.load(open(f"new/{N}/d/strip.json"))["w"]*8*json.load(open(f"new/{N}/d/strip.json"))["um"]*1e-4); w=learn(QT); p,q=shapes(N,a,b,rows=[int(v) for v in sys.argv[5:7]] if len(sys.argv)>6 else None); print(N,a,round(b,1),*judge(w,p,q))
