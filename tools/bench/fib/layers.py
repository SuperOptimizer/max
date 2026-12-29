"""layers.py CUT MOVED CT OUT WINDOWS SEED VARIANTS ..   what a move does to the fibres of both layers of the sheet, to the ground's soundness and to its nearness to the face, on windows of 3 x 3 cm by lot (docs/fibre.md, 15). CUT, MOVED, OUT as src/mend.c reads them; CT.zarr at the strip's pitch
variants: Q the surface before, N the moved one, T the move turned round, Dx the move laid smooth over x nodes, Wx the same with nodes that have a face of their own leading (EV: FACED.face.i2), Mk its median over k x k nodes, Ax,y smooth over x along the strip and y along the height, @FILE another surface; +g: then what tore or kinked laid smoother (face.py lay)
CENTRE: the scroll's middle, z y x a line; JOBS (10); MEND: the program (./mend); GB (16), THREADS (24)"""
import sys,os,subprocess,numpy as np; D=os.path.dirname(os.path.abspath(__file__)); sys.path[:0]=[D,D+"/../.."]
from scipy import ndimage as ndi
from concurrent.futures import ProcessPoolExecutor
import tight as TI, face as FG
MEND,TH=os.environ.get("MEND","./mend"),os.environ.get("THREADS","24")
O,N,CT,OUT=sys.argv[1:5]; K=int(sys.argv[5]); SEED=int(sys.argv[6]); VA=sys.argv[7:]; h,w=(int(v) for v in open(O+".txt").read().split()[:2]); S=400; PAD=24; B=S+2*PAD; G=8; H=len(VA)*(B+G); W=K*(B+G); J=int(os.environ.get("JOBS",10)); EV=os.environ.get("EV","")
def fill(d,m,s): g=ndi.gaussian_filter(m.astype("f8"),s); return np.stack([ndi.gaussian_filter(np.nan_to_num(d[...,j])*m,s) for j in range(3)],-1)/np.maximum(g,1e-6)[...,None]
def med(d,k):
    r=k//2; p=np.pad(d,((r,r),(r,r),(0,0)),constant_values=np.nan); v=np.lib.stride_tricks.sliding_window_view(p,(k,k),axis=(0,1)); return np.nanmedian(v.reshape(*v.shape[:3],-1),-1)
def guard(q,y):   # face.py's, on arrays
    x=q; d=y-x; has=np.isfinite(d[...,0]); y=y.copy(); F0=FG.faults(np.where(has[...,None],x,np.nan))
    for sg in (1,1,1.5,2,2.5,3,4,5,6,8):
        bad=FG.worse(y,F0,has)
        if not bad.any(): break
        m=ndi.binary_dilation(bad,np.ones((3,3)),iterations=1)&has; z=fill(d,has,sg); d[m]=z[m]; y[m]=x[m]+d[m]
    return y
def make(a):
    i,r,c=a; A,Bn=(np.memmap(o+".xyz.f4","f4","r",shape=(h,w,3)) for o in(O,N)); s=np.s_[r-PAD:r+S+PAD,c-PAD:c+S+PAD]; q,n=np.asarray(A[s]).astype("f8"),np.asarray(Bn[s]).astype("f8"); ok=np.isfinite(q[...,0])&np.isfinite(n[...,0]); ev=np.asarray(np.memmap(EV,"i2","r",shape=(h,w,4))[s])[...,1].astype("f8") if EV else 0*q[...,0]; wt=np.clip((ev-60)/240,.03,1); q[~ok]=np.nan; n[~ok]=np.nan; d=n-q; o=[]
    for v in VA:
        v,g=(v[:-2],1) if v.endswith("+g") else (v,0)
        if v=="Q": y=q
        elif v=="N": y=n
        elif v=="T": y=q-d
        elif v[0]=="@": u=np.asarray(np.memmap(v[1:]+".xyz.f4","f4","r",shape=(h,w,3))[s]).astype("f8"); y=np.where(np.isfinite(u)&ok[...,None],u,n)
        else:
            e=d
            if v[0]=="M": k=int(v[1]); e=med(d,k); v=v[2:]
            if v and v[0]=="W": x,*p=v[1:].split("p"); e=fill(np.where(ok[...,None],e,np.nan),ok*(wt**float(p[0]) if p else wt),float(x)); v=""
            if v: e=fill(np.where(ok[...,None],e,np.nan),ok,float(v[1:]) if v[0]=='D' else tuple(float(z) for z in v[1:].split(',')[::-1]))
            y=np.where(ok[...,None],q+e,np.nan)
        o.append(guard(q,y) if g else y)
    F0=FG.faults(q); t=[]
    for y in o: F1=FG.faults(y); t.append([(ok&(p>u)&(p>r_+e))[PAD:-PAD,PAD:-PAD].sum() for p,r_,u,e in zip(F1,F0,*FG.WRONG)]+[(ok&(p>u))[PAD:-PAD,PAD:-PAD].sum() for p,u in zip(F1,FG.WRONG[0])]+[ok[PAD:-PAD,PAD:-PAD].sum()])
    return i,np.array(o,"f4"),np.array(t)
def like(p):
    f=p.astype("f4"); m=p>0; f=np.where(m,f-ndi.uniform_filter(f,17),0); f=ndi.uniform_filter1d(f,3,axis=1); y=np.arange(16,p.shape[0]-32,16); x=np.arange(16,p.shape[1]-16,16)
    a=np.stack([[f[i:i+32,j-6] for j in x] for i in y]); b=np.stack([[f[i:i+32,j+6] for j in x] for i in y]); ok=np.stack([[m[i:i+32,j-6:j+7].all() for j in x] for i in y]); a=a-a.mean(-1,keepdims=True); b=b-b.mean(-1,keepdims=True); return (a*b).sum(-1)/np.maximum(np.sqrt((a*a).sum(-1)*(b*b).sum(-1)),1e-6),ok
def deeper(y):   # the surface 12 voxels further into its own sheet (outwards), along its normals
    m=np.isfinite(y[...,0]); g=fill(np.where(m[...,None],y,np.nan),m,1); N=np.cross(np.gradient(g,axis=0),np.gradient(g,axis=1)); N/=np.maximum(np.linalg.norm(N,axis=-1,keepdims=True),1e-9); return np.where(m[...,None],y+N*6*SG,np.nan)
PL=[("",0),("",2),("",1),("b",3),("b",0),("b",2),("b",1)]   # 0, 3, 6, 9, 12, 15, 18 voxels into the sheet
def read(i):
    R=[]
    for k in range(len(VA)):
        r,c=k*(B+G)+PAD,i*(B+G)+PAD; P=[]
        for b,j in PL:
            f=8 if j==0 else 4; q=np.asarray(np.memmap(f"{OUT}{b}.{j}","u1","r",shape=(H*f,W*f))[r*f:(r+S)*f,c*f:(c+S)*f]); P.append(q.reshape(S*4,2,S*4,2).mean((1,3)) if j==0 else q.astype("f4"))
        mn=lambda L: np.where(np.all([P[l]>0 for l in L],0),np.mean([P[l] for l in L],0),0)
        P+=[mn((0,1,2)),mn((3,4,5,6))]; R.append([(like(u),like(u.T)) for u in P])
    ok=[np.all([R[k][j][t][1] for k in range(len(VA)) for j in range(9)],0) for t in(0,1)]; return [[[R[k][j][t][0][ok[t]].mean() for j in range(9)] for t in(0,1)] for k in range(len(VA))]
if __name__=="__main__":
    g=np.random.default_rng(SEED); X=np.memmap(N+".xyz.f4","f4","r",shape=(h,w,3)); L=[]
    while len(L)<K:
        r,c=int(g.integers(PAD,h-S-PAD)),int(g.integers(PAD,w-S-PAD))
        if np.isfinite(X[r:r+S:4,c:c+S:4,0]).mean()>=.6: L.append((len(L),r,c))
    Z=np.memmap(OUT+".xyz.f4","f4","w+",shape=(H,W,3)); Z[:]=np.nan; T=0
    with ProcessPoolExecutor(J) as e:
        for i,o,t in e.map(make,L):
            T=T+t
            for k in range(len(VA)): Z[k*(B+G):k*(B+G)+B,i*(B+G):i*(B+G)+B]=o[k]
    A=np.array([[float(v) for v in l.split()[:3]] for l in open(os.environ["CENTRE"]) if l.strip() and l.strip()[0] in "0123456789-"]); Z2=np.memmap(OUT+"b.xyz.f4","f4","w+",shape=(H,W,3)); Z2[:]=np.nan
    for i in range(K):
        b=np.asarray(Z[:B,i*(B+G):i*(B+G)+B]).astype("f8"); SG=1; e=deeper(b)-b; z=2*b[...,0]; ra=np.stack([0*z,2*b[...,1]-np.interp(z,A[:,0],A[:,1]),2*b[...,2]-np.interp(z,A[:,0],A[:,2])],-1); t=np.nanmean(np.sign((e*ra).sum(-1))); SG=1 if t>0 else -1;
        for k in range(len(VA)): q=np.s_[k*(B+G):k*(B+G)+B,i*(B+G):i*(B+G)+B]; Z2[q]=deeper(np.asarray(Z[q]).astype("f8"))
    Z2.flush(); del Z2; np.full((H,W),3,"u1").tofile(OUT+"b.g.u8"); open(OUT+"b.txt","w").write("%d %d 0 0 4.0\n"%(H,W))
    Z.flush(); np.full((H,W),3,"u1").tofile(OUT+".g.u8"); open(OUT+".txt","w").write("%d %d 0 0 4.0\n"%(H,W)); E={"MEND_SENSE":"-1",**os.environ,"MEND_GB":os.environ.get("GB","16")}
    subprocess.run([MEND,"flat",OUT,CT,OUT,TH],check=True,env=E,stdout=subprocess.DEVNULL); subprocess.run([MEND,"flat",OUT+"b",CT,OUT+"b",TH],check=True,env=E,stdout=subprocess.DEVNULL); print("drawn",flush=True)
    with ProcessPoolExecutor(J) as e: R=np.array(list(e.map(read,range(K))))   # window, variant, kind, depth
    D=R-R[:,:1]; print("against %s: level fibres 0 3 6 | 9 12 15 18 voxels into the sheet, mean of 0..6, mean of 9..18 || upright, the same || newly torn, kinked, folded, zigzag, per thousand"%VA[0]); print("%-10s"%VA[0]," || ".join(" ".join("%.3f"%R[:,0,q,j].mean() for j in range(9)) for q in(0,1)))
    for k,v in enumerate(VA):
        a=" | ".join(" ".join("%+.3f"%D[:,k,s,j].mean() for j in range(9)) for s in(0,1)); er=np.max(D[:,k].std(0))/K**.5; print("%-10s %s (+-%.3f) | %s ; %s"%(v,a,er," ".join("%.2f"%(1000*z/T[k,8]) for z in T[k,:4])," ".join("%.2f"%(1000*z/T[k,8]) for z in T[k,4:8])),flush=True)
    subprocess.run([MEND,"tight",OUT,CT,OUT+".f4",TH,"3","1"],check=True,env=E,stdout=subprocess.DEVNULL); t=TI.load(OUT+".f4"); f=np.concatenate(list(ProcessPoolExecutor(J).map(TI.face,np.array_split(t[:,5:],60)))); r,c=t[:,0].astype(int),t[:,1].astype(int); vk,wi=r//(B+G),c//(B+G); y,x=r%(B+G)-PAD,c%(B+G)-PAD; ok=(y>=0)&(y<S)&(x>=0)&(x<S)&np.isfinite(f)
    for P in(1,9,18):   # patches of so many nodes
        A={}
        for k in range(len(VA)):
            q=ok&(vk==k); n=S//P+1; key=(wi*n*n+(y//P)*n+x//P)[q]; v=f[q]; o=np.lexsort((v,key)); key,v=key[o],v[o]; u,st,ct=np.unique(key,return_index=True,return_counts=True); m=ct>=(1 if P==1 else .5*(P/3)**2); A[k]=dict(zip(u[m].tolist(),((v[(st+(ct-1)//2)]+v[st+ct//2])/2)[m].tolist()))
        com=sorted(set.intersection(*[set(a) for a in A.values()])) if P>1 else None; print("patches of %d nodes (%.2f mm)%s"%(P,P*.0749,"" if P==1 else ", %d of them"%len(com)))
        for k,v in enumerate(VA): z=np.array(list(A[k].values()) if P==1 else [A[k][i] for i in com]); M=np.median(z); print("   %-7s middle %.2f within .5 %.3f 1 %.3f 2 %.3f, over 4 %.3f; middle half within %.2f"%(v,M,(abs(z-M)<=.5).mean(),(abs(z-M)<=1).mean(),(abs(z-M)<=2).mean(),(abs(z-M)>4).mean(),np.median(abs(z-M))),flush=True)
    [os.remove(OUT+x) for x in(".xyz.f4",".g.u8",".f4",".0",".1",".2",".3",".4","b.xyz.f4","b.g.u8","b.0","b.1","b.2","b.3","b.4","b.txt")]
