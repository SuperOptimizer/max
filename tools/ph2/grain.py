"""grain.py make: the windows of why-seenx.lst and why-newx.lst that are read from scans of 2.4 um, brought to a scan of 9.36 um, a: averaged (each cell the mean of the scan's voxels in it), b: then with the measured model of a real 9.362 um scan (degmodel-v1:
blur .8 of a cell along z and .6 across, its curve, its noise at full strength): gr/a.zarr, gr/b.zarr, a window a tile of 352 cells along z, zarr v2 without codec. Lists of the same places, labels and order for first24 and infer --at: gr/f.lst (as it is), a.lst, b.lst,
and r.lst: the same places in the scroll's real scan of 8.6 to 9.4 um, where the mix has one (few.lst: f's lines of those); each window's middle within a voxel. In /root/ph2/run
grain.py table NET..: gr/{f,a,b,r}-NET.bin side by side, paired by place"""
import sys,os,json,numpy as np; sys.path.insert(0,"/root/max/tools"); sys.path.insert(0,"/root/max/tools/ph1"); from zr import read
T=352; U=9.36; D0=os.environ.get("GR","gr"); V=os.environ.get("VARIANTS","ab")   # and of b's parts: c the blur alone, d the curve alone, e the noise alone, g blur and noise (what the trainer gives)
def mat(t): return np.array(t[8:20],float).reshape(3,4)
def coarse():
    C={}
    for l in open("mix.lst"):
        t=l.split()
        if len(t)==20 and float(t[6])>5 and "0172" not in t[7] and (t[7] not in C or "vctomo" in t[4]): C[t[7]]=(t[4],float(t[6]),mat(t))
    return C
def windows():
    L=[(w,l.split()) for w in ("seen","new") for l in open(f"why-{w}x.lst") if float(l.split()[6])<3.5]; C=coarse(); return [(w,t) for w,t in L if w=="new" and t[7] in C and "0500p2" not in t[7]] if "NEW" in os.environ else L
def down(n,k,d):   # [T][n]: the share of the fine voxels 0..n-1 in each cell, cell c centred at 584 + (c - 176) k
    c=584+(np.arange(T)-T/2)*k; a=np.maximum(np.minimum(c[:,None]+k/2,np.arange(n)+.5)-np.maximum(c[:,None]-k/2,np.arange(n)-.5),0); return (a/k).astype(np.float32)
def blur(v,s,ax):
    r=int(np.ceil(4*s)); w=np.exp(-.5*(np.arange(-r,r+1)/s)**2); w/=w.sum(); o=0; p=[(0,0)]*3; p[ax]=(r,r); q=np.pad(v,p)
    for i,x in enumerate(w): o=o+x*np.take(q,range(i,i+v.shape[ax]),ax)
    return o.astype(np.float32)
def one(j):
    i,t=j
    if all(os.path.exists(D0+f"/{v}.zarr/0/{2*i+z}/{y}/{x}") for v in V for z in (0,1) for y in (0,1) for x in (0,1)): return 0
    o=np.array(t[:3],int); d=int(t[3]); k=U/float(t[6]); u=read(t[4],*o,d,d,d); W=down(d,k,d); s=np.zeros((T,)*3,np.float32); n=np.zeros((T,)*3,np.float32); R=[np.nonzero(W[c])[0] for c in range(T)]
    M=max(len(r) for r in R); I=np.array([[min((r[0] if len(r) else 0)+j,d-1) for j in range(M)] for r in R]); X=np.array([[W[c,r[j]] if j<len(r) else 0 for j in range(M)] for c,r in enumerate(R)],np.float32)   # (few of a row's weights are not 0)
    def red(p):
        q=0; o=0
        for j in range(M): q=q+X[:,j,None]*p[I[:,j]]
        for j in range(M): o=o+X[:,j]*q[:,I[:,j]]
        return o
    for c in range(T):
        p=q=0
        for z in R[c]: p=p+W[c,z]*u[z]; q=q+W[c,z]*(u[z]>0)
        if len(R[c]): s[c]=red(p); n[c]=red(q)
    ok=n>.5; a=np.where(ok,s/np.maximum(n,1e-6),0).astype(np.float32); D=open("/root/degrade9.bin","rb").read(); curve=np.frombuffer(D,"<f4",256); sd=np.frombuffer(D,"<f4",256,1024); N=np.frombuffer(D,np.int8,192**3,2048).reshape((192,)*3)
    m=ok.astype(np.float32); bl=a; r=np.random.default_rng(i); h=r.integers(0,192,3); W3=N[np.ix_(*[(np.arange(T)+q)%192 for q in h])]/32
    for x,g in enumerate((.8,.6,.6)): bl=blur(bl,g,x); m=blur(m,g,x)
    bl=np.where(ok,bl/np.maximum(m,1e-3),0)
    def look(x,cu,no): g=np.clip(x,0,255).astype(int); return x+(curve[g]-g if cu else 0)+(W3*sd[g] if no else 0)
    F=dict(a=lambda:a,b=lambda:look(bl,1,1),c=lambda:bl,d=lambda:look(a,1,0),e=lambda:look(a,0,1),g=lambda:look(bl,0,1))
    for v in V:
        x=F[v]()
        x=np.where(ok,np.clip(np.rint(x),1,255),0).astype(np.uint8)
        for q in np.ndindex(2,2,2):
            f=D0+f"/{v}.zarr/0/{2*i+q[0]}/{q[1]}/{q[2]}"; os.makedirs(os.path.dirname(f),exist_ok=True); x[tuple(slice(e*176,(e+1)*176) for e in q)].tofile(f+".t"); os.replace(f+".t",f)
    return 1
def line(o,d,ct,um,lab,A): return " ".join(map(str,[*(int(v) for v in o),d,ct,"-",um,lab]))+" "+" ".join("%.9g"%v for v in A.ravel())+"\n"
def make():
    from multiprocessing import Pool
    J=windows(); C=coarse(); F={v:[] for v in ("f","few","r",*V)}; os.makedirs(D0,exist_ok=True); w=open(D0+"/which.txt","w")
    for i,(s,t) in enumerate(J):
        A=mat(t); k=U/float(t[6]); q=A.copy(); q[:,:3]*=k; q[:,3]+=A[:,:3]@(np.array(t[:3],int)+584.-(np.array([i*T,0,0])+T/2)*k); w.write(f"{s} {t[7]}\n"); F["f"].append(" ".join(t)+"\n")
        for v in V: F[v].append(line((i*T,0,0),T,f"/root/ph2/run/{D0}/{v}.zarr/0",U,t[7],q))
        if t[7] in C:
            ct,um,B=C[t[7]]; p=np.linalg.solve(B[:,:3],A[:,:3]@(np.array(t[:3],int)+584.)+A[:,3]-B[:,3]); d=384 if um<9 else 352; F["r"].append(line(2*np.round((p-d/2)/2),d,ct,um,t[7],B)); F["few"].append(F["f"][-1])
    for v,x in F.items(): open(D0+f"/{v}.lst","w").writelines(x); print(v,len(x))
    for v in V: os.makedirs(D0+f"/{v}.zarr/0",exist_ok=True); json.dump(dict(zarr_format=2,shape=[len(J)*T,T,T],chunks=[176]*3,dtype="|u1",compressor=None,fill_value=0,order="C",filters=None,dimension_separator="/"),open(D0+f"/{v}.zarr/0/.zarray","w"))
    with Pool(int(os.environ.get("JOBS","8"))) as P: print("GRAINMADE",sum(P.imap_unordered(one,[(i,t) for i,(_,t) in enumerate(J)])),"of",len(J))
if __name__=="__main__" and sys.argv[1]=="make": make()
